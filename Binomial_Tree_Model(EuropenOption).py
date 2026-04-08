import math 

def Binomial_European_Call(stock, up, down, rate, exercise, periods):
    stock_up = 1 + up
    stock_down = 1 +down
    Rate = 1 + rate
    
    Pu = (Rate-stock_down) / (stock_up - stock_down)
    Pd = (stock_up - Rate) / (stock_up - stock_down)

    Su = Pu / Rate
    Sd = Pd / Rate

    Binomial_European_Call = 0

    for n in range(periods+1):
        endprice = stock * (stock_up ** n) * (stock_down ** (periods - n))
        optionCashflow = max(endprice - exercise, 0)
        discountFactor = (Su ** n ) * (Sd ** (periods - n))
        occurance = math.comb(periods , n)

        Binomial_European_Call =  Binomial_European_Call + optionCashflow * discountFactor * occurance
    
    return Binomial_European_Call

def Binomial_European_Put(stock, up, down, rate, exercise, periods):

    calloption = Binomial_European_Call(stock, up, down, rate, exercise, periods)
    Binomial_European_Put = calloption + exercise /(1 + rate) ** periods - stock

    return Binomial_European_Put

# stock = 50
# up = 0.1
# down = -0.03
# rate = 0.06
# exercise = 50
# periods = 10

# call = Binomial_European_Call(stock,up,down,rate,exercise,periods)
# put = Binomial_European_Put(stock,up,down,rate,exercise,periods)

# print(call , put)
