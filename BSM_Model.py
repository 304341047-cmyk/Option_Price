import numpy as np
import scipy.stats as st

def d(S,K,r,T,sigma):
    d1 = (np.log(S/K)+(r + (sigma ** 2)/2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return (d1,d2)

def delta(S,K,r,T,sigma,n):
    d1 = d(S,K,r,T,sigma)[0]
    delta = n * st.norm.cdf(n * d1)
    return delta

def gamma(S,K,r,T,sigma):
    d1 = d(S,K,r,T,sigma)[0]
    gamma = st.norm.pdf(d1) / (S * sigma * np.sqrt(T))
    return gamma

def vega(S,K,r,T,sigma):
    d1 = d(S,K,r,T,sigma)[0]
    vega = (S * st.norm.pdf(d1) * np.sqrt(T)) / 100
    return vega

def theta(S,K,r,T,sigma,n):
    d1 = d(S,K,r,T,sigma)[0]
    d2 = d(S,K,r,T,sigma)[1]
    theta = (-1 * (S * st.norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - n * r * K *np.exp(-r * T) * st.norm.cdf(n * d2)) / 365
    return theta

def BSM_Option_Price(S,K,r,T,sigma,q,n):
    d1 = d(S,K,r,T,sigma)[0]
    d2 = d(S,K,r,T,sigma)[1]
    if n == 1:
        BSM_Call = S * np.exp(-q * T) * st.norm.cdf(n * d1) - K * np.exp(-r * T) * st.norm.cdf(n * d2)
        return BSM_Call
    else:
        BSM_Put = K * np.exp(-r * T) * st.norm.cdf(n * d2) - S * np.exp(-q * T) * st.norm.cdf(n * d1)
        return BSM_Put


# S = 276.10
# K = 230
# r = 0.16/100
# T = 58 / 365
# sigma = 0.407530933
# q = 0
# n = 1
