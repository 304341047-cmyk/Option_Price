import numpy as np
import matplotlib.pyplot as plt
import time
# ---------------------Monte Carlo European Option--------------------------------
def MC_European_Option(S,K,r,T,sigma,n,simulations):
    payoff = []
    discount = np.exp(-r * T)
    for i in range(simulations):
        MC_Stock_price = S * np.exp((r - 0.5 * sigma ** 2)* T + sigma * np.sqrt(T) * np.random.randn())
        if n == 1:
            payoff.append(max(MC_Stock_price-K,0))
        else:
            payoff.append(max(K-MC_Stock_price,0))      
    
    Option_Price = discount * sum(payoff) / simulations
    return Option_Price
# ----------------------Monte Carlo Asian Option-----------------------------------
def MC_Asian_Option(S,K,r,T,sigma,n,simulations,Periods):
    
    deltaT = T / Periods
    discount = np.exp(-r * T)
    MC_Payoff = []
    # start_time = time.time()

    for i in range(simulations):
        MC_Stock_price = S
        Stock_Price = []

        for j in range(Periods):
            MC_Stock_price = MC_Stock_price * np.exp((r - 0.5 * sigma ** 2) * deltaT + np.random.randn()* sigma * np.sqrt(deltaT))
            Stock_Price.append(MC_Stock_price)
        
        Stock_Price.append(S)
        Average_Stock_Price = np.average(Stock_Price)    
                
        if n == 1:
            Payoff = max(Average_Stock_Price-K,0)
        else:
            Payoff = max(K-Average_Stock_Price,0)
        
        MC_Payoff.append(Payoff)

    # elapsed_time = time.time() - start_time
    # print(f"计算耗时：{elapsed_time:.3f}s")

    Discount_Payoff = [i * discount for i in MC_Payoff]
    Option_Mean = np.mean(Discount_Payoff)
    Std_Error = np.std(Discount_Payoff)/np.sqrt(simulations)

    print(f"期权价格: {Option_Mean:.4f}")
    print(f"标准误差: {Std_Error:.6f}")
    print(f"95%置信区间: [{Option_Mean-1.96*Std_Error:.4f}, {Option_Mean+1.96*Std_Error:.4f}]")

    return Option_Mean,Std_Error
# ----------------------Monte Carlo Barrier Option-----------------------------------
def MC_Barrier_IN_Option(S,K,r,T,sigma,Barrier,n,simulations,Periods):
    discount = np.exp(-r * T)
    MC_Payoff = []
    for i in range(simulations):
        MC_Stock_price = S
        Knocked_In = False

        for j in range(Periods):
            MC_Stock_price = MC_Stock_price * np.exp((r - 0.5 * sigma ** 2) * (T/Periods) + np.random.randn()* sigma * np.sqrt(T/Periods))
            if (n == 1 and MC_Stock_price >= Barrier) or (n == -1 and MC_Stock_price <= Barrier):
                Knocked_In = True
                break
            
        if Knocked_In:
            if n == 1:
                Payoff = max(MC_Stock_price - K,0)
            else:
                Payoff = max(K - MC_Stock_price,0)
       
        else:
            Payoff = 0
        
        MC_Payoff.append(Payoff)

    Option_Price = discount * sum(MC_Payoff) / simulations
    return Option_Price

def MC_Barrier_OUT_Option(S,K,r,T,sigma,Barrier,n,simulations,Periods):
    discount = np.exp(-r * T)
    MC_Payoff = []
    for i in range(simulations):
        MC_Stock_price = S
        Knocked_Out = False

        for j in range(Periods):
            MC_Stock_price = MC_Stock_price * np.exp((r - 0.5 * sigma ** 2) * (T/Periods) + np.random.randn()* sigma * np.sqrt(T/Periods))
            if (n == 1 and MC_Stock_price >= Barrier) or (n == -1 and MC_Stock_price <= Barrier):
                Knocked_Out = True
                break
        
        if Knocked_Out:
            Payoff = 0
        else:
            if n == 1:
                Payoff = max(MC_Stock_price - K,0)
            else:
                Payoff = max(K - MC_Stock_price,0)
        
        MC_Payoff.append(Payoff)

    Option_Price = discount * sum(MC_Payoff) / simulations
    return Option_Price
# ----------------------Monte Carlo American Option-----------------------------------
def MC_American_Option(S, K, r, T, sigma,n,simulations,Periods):
    """
    使用最小二乘蒙特卡洛(LSM)方法为美式期权定价
    """
    # 1. 生成股价路径
    dt = T / Periods
    discount = np.exp(-r * dt)
    
    # 随机数生成
    Z = np.random.normal(0, 1, (Periods, simulations))
    
    # 股价路径矩阵
    S = np.zeros((Periods + 1, simulations))
    S[0, :] = S

    for t in range(1, Periods + 1):
        S[t, :] = S[t-1, :] * np.exp((r - 0.5 * sigma**2) * dt  + sigma * np.sqrt(dt) * Z[t-1, :])
    
    # 2. 计算到期日收益
    if n == -1:
        payoff = np.maximum(K - S, 0)
    else:  # call option
        payoff = np.maximum(S - K, 0)
    
    # 3. 初始化价值矩阵
    V = np.zeros_like(payoff)
    V[-1, :] = payoff[-1, :]
    
    # 4. 向后递归 (最小二乘蒙特卡洛)
    for t in range(Periods - 1, 0, -1):
        # 筛选实值期权路径
        in_the_money = payoff[t, :] > 0
        
        if np.sum(in_the_money) > 0:
            # 使用二次多项式回归估计继续持有价值
            X = S[t, in_the_money].reshape(-1, 1)
            Y = V[t + 1, in_the_money] * discount
            
            # 构建设计矩阵 [1, S, S^2]
            X_poly = np.column_stack([np.ones_like(X), X, X**2])
            
            # 最小二乘回归
            coeff = np.linalg.lstsq(X_poly, Y, rcond=None)[0]
            
            # 估计继续持有价值
            continuation_value = np.zeros(simulations)
            X_all = np.column_stack([np.ones(simulations), S[t, :], S[t, :]**2])
            continuation_value = X_all @ coeff
            
            # 执行决策: 比较立即行权价值与继续持有价值
            exercise_value = payoff[t, :]
            V[t, :] = np.where(exercise_value > continuation_value, exercise_value, V[t + 1, :] * discount)
        else:
            V[t, :] = V[t + 1, :] * discount
    
    # 5. 计算期权价格 (折现到初始时间)
    option_price = np.mean(V[1, :] * discount)
    
    return option_price

# 示例使用
if __name__ == "__main__":
    # 参数设置
    S = 100      # 初始股价
    K = 100       # 行权价
    T = 1.0       # 到期时间(年)
    r = 0.05      # 无风险利率
    sigma = 0.2   # 波动率
    Periods = 50  # 时间步数
    simulations = 10000  # 模拟路径数
    
    # 计算美式看跌期权价格
    american_put_price = MC_American_Option(S, K, r, T, sigma,-1,simulations,Periods)
    print(f"美式看跌期权价格: {american_put_price:.4f}")
    # 计算美式看涨期权价格
    american_call_price = MC_American_Option(S, K, r, T, sigma,1,simulations,Periods)
    print(f"美式看涨期权价格: {american_call_price:.4f}")


S = 50
K = 50
r = 0.06
T = 2
sigma = 0.22
n = -1
simulations = 100000
Periods = 1
Barrier = 40

up_and_in_call = MC_Barrier_IN_Option(S,K,r,T,sigma,Barrier,n,simulations,Periods)
call = MC_European_Option(S,K,r,T,sigma,n,simulations)

call,std = MC_American_Option(S,K,r,T,sigma,n,simulations,Periods)