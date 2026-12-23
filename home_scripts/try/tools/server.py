"""ms_server.py, but loading a model does not rewrite model_config.txt in its run folder (the project folder can be over its quota)."""
import os, runpy, sys
ROOT = os.environ["G1_4D_ROOT"]
sys.path[:0] = [ROOT, os.path.join(ROOT, "g1_4d"), os.path.join(ROOT, "comp_diffuser_release")]
import diffuser.utils.config as c
call = c.Config.__call__
def no_write(self, *a, **k):
    vars(self).pop("savepath", None)
    return call(self, *a, **k)
c.Config.__call__ = no_write
sys.argv = [os.path.join(ROOT, "g1_4d/ms_server.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
