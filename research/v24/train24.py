"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import math

LR={10:.0013,100:.0019,1000:.0028}


CHUNK=1024


SEED=2401


ALPHA=.75


ARM=('kd','ce','plain','mlp')


def rate(step,total,base):
    p=step/total
    warm=min(128,max(total//16,4))
    if step<=warm:return base*step/warm
    if p<.45:return base
    return base*(.12+.44*(1+math.cos(math.pi*(p-.45)/.55)))
