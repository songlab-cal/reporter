"""Diagnostic native GELU with a stable normal CDF; no CPU tensor fallback.

Positive-tail rational coefficients are from Cephes ndtr, published in SciPy:
https://github.com/scipy/xsf/blob/main/include/xsf/cephes/ndtr.h
Copyright 1984, 1987, 1988, 1992 by Stephen L. Moshier.
The small-argument branch uses the ordinary Taylor series for erf.
"""
import math
import torch
P=[2.46196981473530512524E-10,5.64189564831068821977E-1,7.46321056442269912687E0,4.86371970985681366614E1,1.96520832956077098242E2,5.26445194995477358631E2,9.34528527171957607540E2,1.02755188689515710272E3,5.57535335369399327526E2]
Q=[1.,1.32281951154744992508E1,8.67072140885989742329E1,3.54937778887819891062E2,9.75708501743205489753E2,1.82390916687909736289E3,2.24633760818710981792E3,1.65666309194161350182E3,5.57535340817727675546E2]
R=[5.64189583547755073984E-1,1.27536670759978104416E0,5.01905042251180477414E0,6.16021097993053585195E0,7.40974269950448939160E0,2.97886665372100240670E0]
S=[1.,2.26052863220117276590E0,9.39603524938001434673E0,1.20489539808096656605E1,1.70814450747565897222E1,9.60896809063285878198E0,3.36907645100081516050E0]
def polynomial(x,coefficients):
    value=torch.full_like(x,coefficients[0])
    for c in coefficients[1:]:value=value*x+c
    return value
_EXP_TABLES={}
def accurate_exp(x):
    # Split ln(2) keeps the range-reduction product exact for useful FP32 exponents.
    clipped=x.clamp(-87.,87.)
    k=torch.floor(clipped*math.log2(math.e)+.5)
    r=(clipped-k*.693145751953125)-k*1.428606765330187e-6
    coefficients=[1/math.factorial(n) for n in range(8,-1,-1)]
    key=str(x.device)
    if key not in _EXP_TABLES:
        _EXP_TABLES[key]=torch.tensor([math.ldexp(1.,i) for i in range(-126,127)],dtype=torch.float32).to(x.device)
    scale=_EXP_TABLES[key].index_select(0,(k+126).flatten().long()).reshape(x.shape)
    value=polynomial(r,coefficients)*scale
    return torch.where(x < -87.,torch.zeros_like(x),value)
def cdf(x,refine_exp=False):
    z=x*math.sqrt(.5);a=z.abs();small=a.clamp_max(1.)
    coefficients=[(-1.)**n/(math.factorial(n)*(2*n+1)) for n in range(12,-1,-1)]
    erf=small*(2/math.sqrt(math.pi))*polynomial(small*small,coefficients)
    bounded=a.clamp(1.,26.)
    ratio=torch.where(bounded<8.,polynomial(bounded,P)/polynomial(bounded,Q),polynomial(bounded,R)/polynomial(bounded,S))
    exponential=accurate_exp(-bounded*bounded) if refine_exp else torch.exp(-bounded*bounded)
    tail=torch.where(a<1.,1-erf,exponential*ratio)
    tail=torch.where(a>26.,torch.zeros_like(tail),tail)
    return torch.where(z<0,.5*tail,1-.5*tail)
class StableGELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,refine_exp):
        ctx.save_for_backward(x);ctx.refine_exp=refine_exp
        v=x.float();return (v*cdf(v,refine_exp)).to(x.dtype)
    @staticmethod
    def backward(ctx,gradient):
        x,=ctx.saved_tensors;v=x.float()
        pdf=(accurate_exp(-.5*v*v) if ctx.refine_exp else torch.exp(-.5*v*v))/math.sqrt(2*math.pi)
        return (gradient.float()*(cdf(v,ctx.refine_exp)+v*pdf)).to(x.dtype),None
def gelu(x,refine_exp=True):return StableGELU.apply(x,refine_exp)
