"""Numerical integration of signed heel between actual 0.05 s Fossen endpoints."""
def native_moments(start_deg, states):
    sq=over=excess=0.
    a=float(start_deg)
    for state in states:
        b=float(state.heel)
        sq+=a*a+a*b+b*b
        if abs(a)>10. or abs(b)>10.:
            for sign in (-1.,1.):
                x,y=sign*a-10.,sign*b-10.
                if x>0. and y>0.:
                    over+=1.
                    excess+=.5*(x+y)
                elif x>0. or y>0.:
                    hi=max(x,y)
                    frac=hi/abs(x-y)
                    over+=frac
                    excess+=.5*frac*hi
        a=b
    return (.05*sq/3.,.05*over,.05*excess)
