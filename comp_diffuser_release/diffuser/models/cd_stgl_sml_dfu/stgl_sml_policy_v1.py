import numpy as np
import torch, einops, pdb, time
import diffuser.utils as utils
from diffuser.guides.comp.cd_sml_policies import Trajectories_invdyn

from diffuser.models.cd_stgl_sml_dfu import Stgl_Sml_GauDiffusion_InvDyn_V1
from diffuser.models.cd_stgl_sml_dfu.soccer_v7_kick import (
    V7Context, format_diag, normalizer_affine, resolve_state_indices,
)
from diffuser.models.helpers import apply_conditioning
from diffuser.guides.comp.traj_blender import Traj_Blender
from diffuser.utils.cp_utils.plan_utils import split_trajs_list_by_prob
        

class Stgl_Sml_Policy_V1:

    def __init__(self, diffusion_model, 
                 normalizer, 
                 pol_config,
                 tj_blder_config,
                 ):
        """
        pick_type: how to pick from top_n
        """
        self.diffusion_model: Stgl_Sml_GauDiffusion_InvDyn_V1 = diffusion_model
        self.diffusion_model.eval() ## NOTE: must be the ema one
        self.normalizer = normalizer
        self.action_dim = normalizer.action_dim
        
        self.n_comp = pol_config['ev_n_comp']
        self.top_n = pol_config['ev_top_n'] ## 5
        self.pick_type = pol_config['ev_pick_type'] ## thresholding is also fine?
        assert self.pick_type in ['first', 'rand'] ## smallest dist or randomly pick one
        
        self.cp_infer_t_type = pol_config.get('ev_cp_infer_t_type', 'interleave')

        ## blender_type, exp_beta
        self.tj_blder = Traj_Blender(diffusion_model, normalizer, **tj_blder_config)
        self.ncp_pred_time_list = [] ## a list of tuple [n_comp, sampling_time]

        ## ----- Soccer V7 kick guidance -----
        self.v7_cfg = diffusion_model.v7_cfg
        self.v7_obs_select_dim = pol_config.get('obs_select_dim', None)
        if self.v7_cfg.enabled:
            assert self.v7_obs_select_dim is not None, \
                'V7 needs obs_select_dim in pol_config to locate the ball state'
            self.v7_state_idxs = resolve_state_indices(self.v7_obs_select_dim)
            utils.print_color(
                f'[Soccer V7] ant_xy={self.v7_state_idxs[0]} ball_xy={self.v7_state_idxs[1]} '
                f'ball_vel={self.v7_state_idxs[2]}', c='y')

    @property
    def device(self):
        parameters = list(self.diffusion_model.parameters())
        return parameters[0].device

    ## ------------------------- Soccer V7 kick guidance -------------------------

    def _v7_prepare_context(self, st_gl_raw):
        """Build the per-plan kick geometry from the un-normalized start/goal.

        st_gl_raw: np (2, n_probs, dim), [[start], [goal]] in raw MuJoCo units.
        """
        if not self.v7_cfg.enabled:
            return None

        ant_xy_idx, ball_xy_idx, ball_vel_idx = (
            list(i) if i is not None else None for i in self.v7_state_idxs)
        device = self.device

        st_raw = np.asarray(st_gl_raw, dtype=np.float32)
        ball_start = st_raw[0][:, ball_xy_idx]
        ball_goal = st_raw[1][:, ball_xy_idx]
        ant_goal = st_raw[1][:, ant_xy_idx]

        direction = ball_goal - ball_start
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        ## a ball that is already at its goal gives no direction; fall back to
        ## the ant->ball direction so the energy stays well defined
        fallback = ball_start - st_raw[0][:, ant_xy_idx]
        fb_norm = np.linalg.norm(fallback, axis=-1, keepdims=True)
        direction = np.where(norm > 1e-6, direction, fallback)
        norm = np.where(norm > 1e-6, norm, np.maximum(fb_norm, 1e-6))
        u = direction / norm

        offset, scale = normalizer_affine(self.normalizer, device)
        to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        ctx = V7Context(offset=offset, scale=scale, u=to_t(u),
                        ball_goal=to_t(ball_goal), ant_goal=to_t(ant_goal),
                        ant_xy_idx=ant_xy_idx, ball_xy_idx=ball_xy_idx,
                        ball_vel_idx=ball_vel_idx)
        self.diffusion_model.set_v7_runtime_context(ctx)
        return ctx

    def _v7_score_trajs(self, trajs_un, ctx):
        """Kick energy of finished, un-normalized candidate trajectories.

        trajs_un: np (B, hzn, dim) in raw MuJoCo units. Returns np (B,) costs.
        """
        ant_xy_idx, ball_xy_idx, ball_vel_idx = (
            list(i) if i is not None else None for i in self.v7_state_idxs)
        device = self.device
        arr = torch.tensor(np.asarray(trajs_un, dtype=np.float32), device=device)

        ant = arr[:, :, ant_xy_idx]
        ball = arr[:, :, ball_xy_idx]
        ball_v = arr[:, :, ball_vel_idx] if ball_vel_idx is not None else None

        ctx_b = ctx.expand_to(arr.shape[0])
        _, diag = self.diffusion_model.v7_energy.from_raw(ant, ball, ball_v, ctx_b)
        return utils.to_np(diag['energy']), diag

    def _v7_rerank(self, trajs_un, ctx):
        """Pick the candidate with the lowest kick energy, or None if disabled."""
        if ctx is None or not self.v7_cfg.rerank:
            return None
        arr = np.asarray(trajs_un, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] < 2:
            return None
        if arr.shape[1] <= self.v7_cfg.kick_window + 1:
            return None ## too short for the fixed kick timing

        costs, diag = self._v7_score_trajs(arr, ctx)
        idx = int(np.argmin(costs))
        if self.v7_cfg.debug:
            utils.print_color(
                f'[Soccer V7 rerank] n={len(costs)} selected={idx} '
                f'cost={costs[idx]:.4f} worst={costs.max():.4f}', c='c')
            utils.print_color(format_diag(diag, idx, prefix='[FINAL TRAJ V7]'), c='c')
        return idx



    def gen_cond_stgl_parallel(self, g_cond, debug=False, b_s=1):
        """
        st_gl: *not normed*, np2d [2, ndim], e.g., [ [st], [end] ], [[2,1], [3,4]],
        b_s: batch_size, 10-20+
        """
        assert not self.v7_cfg.enabled, \
            'V7 kick guidance does not support gen_cond_stgl_parallel; use gen_cond_stgl.'

        hzn = self.diffusion_model.horizon
        o_dim = self.diffusion_model.observation_dim ## TODO: obs_dim only?
        # c_shape = [b_s, hzn, o_dim] ## e.g.,(20,160,2)
        

        st_gl = g_cond['st_gl']
        st_gl = torch.tensor(self.normalizer.normalize(st_gl, 'observations'))
        
        
        ## shape: 2, n_probs, dim
        assert st_gl.ndim == 3 and st_gl.shape[0] == 2
        n_probs = st_gl.shape[1]
        
        c_shape = [b_s*n_probs, hzn, o_dim] ## e.g.,(b_s*n_p: 20*10=200,160,2)

        ## 0: tensor (n_parallel_probs,2); hzn-1: same
        ## make sure return is not a view
        stgl_cond = {
            0: einops.repeat(st_gl[0,:,:], 'n_p d -> (n_p rr) d', rr=b_s).clone(),
            hzn-1: einops.repeat(st_gl[1,:,:], 'n_p d -> (n_p rr) d', rr=b_s).clone(),
        }
        # pdb.set_trace() ## check if repeat is correct




        ## Run GPU Planning, x_dfu_all
        ## a list of len n_comp, elem: cuda tensor (b_s*n_p=200 or 400,sm_hzn,dim)
        if self.cp_infer_t_type == 'interleave': ## original our
            trajs_list_lg_b = self.diffusion_model.comp_pred_p_loop_n(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
        
        elif self.cp_infer_t_type == 'gsc': ## Jan 23
            trajs_list_lg_b = self.diffusion_model.comp_pred_p_loop_n_GSC(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
        else:
            raise NotImplementedError

        ## reshape to a list of len n_probs, each elem is a trajs_list

        ## a list of trajs_list(list) for each prob
        trajs_list_acc = split_trajs_list_by_prob(trajs_list_lg_b, n_probs)
        
        out_list = [] ## store output for each problems
        pick_traj_acc = []


        for i_pb in range(n_probs):
            trajs_list = trajs_list_acc[i_pb]

            ## traj picking and merging
            ## get unnormed numpy list, same format
            trajs_list_np_un = utils.get_np_trajs_list(trajs_list, do_unnorm=True, 
                                                    normalizer=self.normalizer)
            ## ranking of all the traj candiates based on the distance of ovlp parts
            s_idxs, dist_per_sam = utils.compute_ovlp_dist(trajs_list_np_un, 
                                                        self.diffusion_model.len_ovlp_cd)
            
            ## list, pick out the topn, from un-normed traj
            trajs_list_topn_np_un = utils.pick_top_n_trajs(trajs_list_np_un, s_idxs, self.top_n)
            ## np, un-normed, shape (B, tot_hzn, dim)
            trajs_list_topn_bl = self.tj_blder.blend_traj_lists(trajs_list_topn_np_un, do_unnorm=False)

            ## pick one traj to execute
            if self.pick_type == 'first':
                pick_traj = trajs_list_topn_bl[0]
            elif self.pick_type == 'rand':
                p_idx = np.random.randint(low=0, high=self.top_n)
                pick_traj = trajs_list_topn_bl[p_idx]
            else:
                raise NotImplementedError

            out = Stgl_Sml_Ev_Pred(pick_traj, trajs_list_topn_bl, trajs_list_np_un)

            out_list.append(out)
            pick_traj_acc.append(out.pick_traj)

        ##
        # pdb.set_trace()
        ## return a list of out and pick_traj
        return out_list, pick_traj_acc







    

    def _debug_final_soccer_pick_traj(
        self,
        pick_traj,
        st_gl_norm,
    ):
        """
        Diagnose the FINAL blended trajectory that is actually executed.

        V6 reports BOTH:
          1) the absolute closest Ant-Ball time anywhere in the trajectory;
          2) the closest contact that occurs early enough to leave the full
             requested release/separation post-contact window.

        Guidance metrics are measured around (2), not around a possibly
        degenerate last-frame closest approach.
        """
        dm = self.diffusion_model

        if not getattr(dm, 'soccer_guidance_enabled', False):
            return
        if not getattr(dm, 'soccer_guidance_debug', False):
            return
        if dm.observation_dim != 17:
            return

        pick_norm = self.normalizer.normalize(
            np.asarray(pick_traj)[None, ...],
            'observations',
        )[0]

        assert pick_norm.ndim == 2
        assert pick_norm.shape[1] == 17

        ant_xy = pick_norm[:, 0:2]
        ball_xy = pick_norm[:, -2:]

        dist = np.linalg.norm(
            ant_xy - ball_xy, axis=-1
        )

        closest_any = int(np.argmin(dist))

        latest_contact = len(pick_norm) - 1

        if getattr(dm, 'release_guidance_enabled', False):
            latest_contact = min(
                latest_contact,
                len(pick_norm)
                - dm.release_guidance_window
                - 1,
            )

        if getattr(dm, 'sep_guidance_enabled', False):
            latest_contact = min(
                latest_contact,
                len(pick_norm)
                - dm.sep_guidance_delay
                - dm.sep_guidance_window,
            )

        latest_contact = max(0, int(latest_contact))

        closest_early = int(
            np.argmin(dist[:latest_contact + 1])
        )

        ball_start = np.asarray(
            st_gl_norm[0, 0, -2:].detach().cpu()
        )
        ball_goal = np.asarray(
            st_gl_norm[1, 0, -2:].detach().cpu()
        )

        u_raw = ball_goal - ball_start
        u_norm = float(np.linalg.norm(u_raw))
        if u_norm > 1e-8:
            u = u_raw / u_norm
        else:
            u = np.zeros_like(u_raw)

        parts = [
            '[FINAL TRAJ V6]',
            f'len={len(pick_norm)}',
            f'closest_any_t={closest_any}',
            f'closest_any_dist={dist[closest_any]:.5f}',
            f'latest_contact_allowed={latest_contact}',
            f'contact_t={closest_early}',
            f'contact_dist={dist[closest_early]:.5f}',
        ]

        if getattr(dm, 'release_guidance_enabled', False):
            d_ant = ant_xy[1:] - ant_xy[:-1]
            d_ball = ball_xy[1:] - ball_xy[:-1]
            rel_forward = (
                (d_ball - d_ant) * u[None, :]
            ).sum(axis=-1)

            r0 = min(
                closest_early,
                len(rel_forward),
            )
            r1 = min(
                r0 + dm.release_guidance_window,
                len(rel_forward),
            )

            mean_rel = (
                float(rel_forward[r0:r1].mean())
                if r1 > r0
                else float('nan')
            )

            parts.extend([
                f'release_steps={r1-r0}',
                f'mean_rel_forward={mean_rel:.5f}',
                f'release_margin={dm.release_guidance_margin:.5f}',
            ])

        if getattr(dm, 'sep_guidance_enabled', False):
            s0 = min(
                closest_early + dm.sep_guidance_delay,
                len(dist),
            )
            s1 = min(
                s0 + dm.sep_guidance_window,
                len(dist),
            )

            if s1 > s0:
                mean_sep = float(dist[s0:s1].mean())
                min_sep = float(dist[s0:s1].min())
            else:
                mean_sep = float('nan')
                min_sep = float('nan')

            parts.extend([
                f'sep_steps={s1-s0}',
                f'mean_sep_dist={mean_sep:.5f}',
                f'min_sep_dist={min_sep:.5f}',
                f'sep_target={dm.sep_guidance_min_dist:.5f}',
            ])

        print(' | '.join(parts))


    ### -------- Oct 20 For Stgl Quan Planning ------
    def gen_cond_stgl(self, g_cond, debug=False, b_s=1):
        """
        Jan 21: Default Version that Support Replan
        st_gl: *not normed*, np2d [2, ndim], e.g., [ [st], [end] ], [[2,1], [3,4]],
        b_s: batch_size, 10-20+
        """
        if self.n_comp == 1:
            return self.gen_1_cond_stgl(g_cond, b_s=b_s)
        
        hzn = self.diffusion_model.horizon
        o_dim = self.diffusion_model.observation_dim ## TODO: obs_dim only?
        c_shape = [b_s, hzn, o_dim] ## e.g.,(20,160,2)
        
        # pdb.set_trace() ## check format

        st_gl_raw = g_cond['st_gl']
        st_gl = torch.tensor(self.normalizer.normalize(st_gl_raw, 'observations'))
        
        ## shape: 2, n_probs, dim
        assert st_gl.ndim == 3 and st_gl.shape[0] == 2
        
        ## make sure return is not a view
        stgl_cond = {
            0: einops.repeat(st_gl[0,:,:], 'n_p d -> (n_p rr) d', rr=b_s).clone(),
            hzn-1: einops.repeat(st_gl[1,:,:], 'n_p d -> (n_p rr) d', rr=b_s).clone(),
        }

        ## arms the V7 energy inside the sampler for this plan only
        v7_ctx = self._v7_prepare_context(st_gl_raw)

        cur_time = time.time()

        ## Run GPU Planning, x_dfu_all
        ## a list of len n_comp, elem: cuda tensor (B,sm_hzn,dim)
        if self.cp_infer_t_type == 'interleave': ## original our
            trajs_list = self.diffusion_model.comp_pred_p_loop_n(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
        
        elif self.cp_infer_t_type == 'same_t': ## Same t denoising, but not parallel
            trajs_list = self.diffusion_model.comp_pred_p_loop_n_same_t(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
            
        elif self.cp_infer_t_type == 'gsc': ## baseline
            trajs_list = self.diffusion_model.comp_pred_p_loop_n_GSC(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
        
        elif self.cp_infer_t_type == 'same_t_p': ## Same t denoising and *parallel*
            trajs_list = self.diffusion_model.comp_pred_p_loop_n_same_t_parallel(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
        
        elif self.cp_infer_t_type == 'ar_back': ## backward autoregressive denosing
            trajs_list = self.diffusion_model.comp_pred_p_loop_n_ar_backward(
                c_shape, stgl_cond, n_comp=self.n_comp, return_diffusion=False)
        else:
            raise NotImplementedError
        
        self.ncp_pred_time_list.append( [self.n_comp,  time.time() - cur_time] ) ## unit: sec


        
        ## note that we can return a lof of stuff
        ## get unnormed numpy list, same format
        trajs_list_np_un = utils.get_np_trajs_list(trajs_list, do_unnorm=True, 
                                                   normalizer=self.normalizer)
        ## ranking of all the traj candiates based on the distance of ovlp parts
        s_idxs, dist_per_sam = utils.compute_ovlp_dist(trajs_list_np_un, 
                                                       self.diffusion_model.len_ovlp_cd)
        
        ## list, pick out the topn, from un-normed traj
        trajs_list_topn_np_un = utils.pick_top_n_trajs(trajs_list_np_un, s_idxs, self.top_n)
        ## np, un-normed, shape (B, tot_hzn, dim)
        trajs_list_topn_bl = self.tj_blder.blend_traj_lists(trajs_list_topn_np_un, do_unnorm=False)

        ## pick one traj to execute
        if self.pick_type == 'first':
            pick_traj = trajs_list_topn_bl[0]
        elif self.pick_type == 'rand':
            p_idx = np.random.randint(low=0, high=self.top_n)
            pick_traj = trajs_list_topn_bl[p_idx]
        else:
            raise NotImplementedError

        ## guidance only biases the sampler; reranking is what guarantees the
        ## executed plan is the best kick among the candidates we drew
        v7_pick_idx = self._v7_rerank(trajs_list_topn_bl, v7_ctx)
        if v7_pick_idx is not None:
            pick_traj = trajs_list_topn_bl[v7_pick_idx]

        self._debug_final_soccer_pick_traj(
            pick_traj,
            st_gl,
        )

        out = Stgl_Sml_Ev_Pred(pick_traj, trajs_list_topn_bl, trajs_list_np_un)

        self.diffusion_model.clear_v7_runtime_context()

        return out
    


    def gen_1_cond_stgl(self, g_cond, debug=False, b_s=1):
        """
        use start goal as condition, do not compose model, just like vanilla DD

        st_gl: *not normed*, np2d [2, ndim], e.g., [ [st], [end] ], [[2,1], [3,4]],
        b_s: batch_size, 10-20+
        """
        
        hzn = self.diffusion_model.horizon
        o_dim = self.diffusion_model.observation_dim
        c_shape = [b_s, hzn, o_dim] ## e.g.,(20,160,2)
        
        # pdb.set_trace() ## check format

        st_gl_raw = g_cond['st_gl']
        st_gl = torch.tensor(self.normalizer.normalize(st_gl_raw, 'observations'))
        
        n_probs = st_gl.shape[1]
        ## shape: 2, n_probs, dim, now only support planning for one problem
        assert st_gl.ndim == 3 and st_gl.shape[0] == 2 and n_probs == 1

        # pdb.set_trace()

        stgl_cond = {
            0: einops.repeat(st_gl[0,:,:], 'n_p d -> (n_p rr) d', rr=b_s).clone(),
            hzn-1: einops.repeat(st_gl[1,:,:], 'n_p d -> (n_p rr) d', rr=b_s).clone(),
        }

        g_cond_1 = {}
        g_cond_1['do_cond'] = 'both_stgl'
        g_cond_1['stgl_cond'] = stgl_cond
        ## uesless placeholder
        g_cond_1['t_type'] = '0'
        g_cond_1['traj_full'] = np.random.random( size=(stgl_cond[0].shape[0],) )

        v7_ctx = self._v7_prepare_context(st_gl_raw)

        pred_trajs = self.diffusion_model.conditional_sample(g_cond=g_cond_1)

        pred_trajs = apply_conditioning(pred_trajs, stgl_cond, 0)



        pred_trajs = utils.to_np(pred_trajs)
        pred_trajs_un = self.normalizer.unnormalize(pred_trajs, 'observations')

        v7_pick_idx = self._v7_rerank(pred_trajs_un, v7_ctx)
        pick_idx = 0 if v7_pick_idx is None else v7_pick_idx

        out = Stgl_Sml_Ev_Pred(pred_trajs_un[pick_idx], 
                               pred_trajs_un, 
                               pred_trajs_un)
        ##
        # pdb.set_trace()

        self.diffusion_model.clear_v7_runtime_context()

        return out





    




    def _format_g_cond(self, g_cond, batch_size):
        
        traj_f = g_cond['traj_full'] 
        ## normalize the traj
        traj_f =  self.normalizer.normalize(traj_f, 'observations')
        traj_f = torch.tensor(traj_f, dtype=torch.float32, device='cuda:0')

        traj_f = einops.repeat(traj_f, 'b h d -> (repeat b) h d', repeat=batch_size)
        
        g_cond['traj_full'] = traj_f
        
        return g_cond


    def gen_cond(self, g_cond, debug=False, batch_size=1):
        '''conditional sampling
        conditioned on start and end chunks, just for sanity test
        '''

        g_cond = self._format_g_cond(g_cond, batch_size)

        
        sample = self.diffusion_model.conditional_sample(g_cond)

        
        actions = np.zeros(shape=(*sample.shape[0:2], self.action_dim))
        sample = utils.to_np(sample)
        actions = self.normalizer.unnormalize(actions, 'actions')
        # actions = np.tanh(actions)
        
        ## extract first action
        action = actions[0, 0]

        # pdb.set_trace()

        # if debug:
        normed_observations = sample[:, :, 0:]
        observations = self.normalizer.unnormalize(normed_observations, 'observations')

        trajectories = Trajectories_invdyn(actions, observations)
        return action, trajectories
        




    

class Stgl_Sml_Ev_Pred:
    def __init__(self, pick_traj, 
                 trajs_list_topn_bl, trajs_list_np_un) -> None:
        '''
        pick_traj: np2d unnormed (tot_hzn,dim), the traj to follow
        trajs_list_topn_bl: np3d unnormed (B,tot_hzn,dim), all topn


        '''
        self.pick_traj = pick_traj
        self.trajs_list_topn_bl = trajs_list_topn_bl
        self.trajs_list_np_un = trajs_list_np_un