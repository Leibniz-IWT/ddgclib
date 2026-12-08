# temporary: render single video frames to check the layout before the full encode
import sys
sys.path.insert(0, '/home/endres/projects/ddgclib/cases_dynamic/capillary_rise_energy_grad/presentation')
import make_deck2_media as m
import numpy as np
from matplotlib import animation
class _NoSave:
    pass
orig = animation.FuncAnimation.save
def fake_save(self, path, writer=None, dpi=None):
    fig = self._fig
    for k in (60,):
        self._func(k)
        fig.savefig(f'/home/endres/projects/ddgclib/cases_dynamic/capillary_rise_energy_grad/presentation/_tmp/vframe_{m._cur}_{k}.png', dpi=dpi)
    open(path, 'wb').write(b'0')
animation.FuncAnimation.save = fake_save
m._MEDIA = m._HERE / '_tmp' / 'vtest_media'
m._MEDIA.mkdir(exist_ok=True)
_orig = m._snap
m._snap = lambda dim, n: _orig(dim, 4 if (dim == 3 and n == 8) else n)
for dim in (2, 3):
    m._cur = dim
    print(dim, m.video_selfcmp(dim))
