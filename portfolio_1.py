# This program tries to optimize the users portfolio using the efficient function

# import python libraries
from pandas_datareader import data as web
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

# import portfolio libraries
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt import risk_models
from pypfopt import expected_returns
from pypfopt.discrete_allocation import DiscreteAllocation , get_latest_prices

assets = ['FB' , 'AMZN' , 'AAPL' , 'NFLX' , 'GOOG']

weights = np.array([0.2 , 0.2 , 0.2 , 0.2])

stock_start_date = '2015-03-01'

today = datetime.today().strftime('%Y-%m-%d')

# make the dataframe
df = pd.DataFrame()

# store the adjusted close price of the stock into the df
for stock in assets:
    df[stock] = web.DataReader(stock , data_source= 'yahoo' , start= stock_start_date , end= today)['Adj Close']

title = 'Portfolio Adjacent. Close price History'

# get the stocks
my_stocks = df

# plot the df
for col in my_stocks.columns.values:
    plt.plot(my_stocks[col] , label = col)
    
plt.title(title)
plt.xlabel('Date' , fontsize= 18)
plt.ylabel('Ajd price in USD($)' , fontsize= 18)
plt.legend(my_stocks.columns.values , loc= 'upper left')
plt.grid(True)
plt.show()

# calculate returns on daily basis
returns = df.pct_change()
print(returns)

# create and show the aualized covariance matrix
cov_mat_annual = returns.cov() * 252
print(cov_mat_annual)

# calculate the portfolio variance
port_variance = np.dot(weights.T , np.dot(cov_mat_annual , weights))
print(port_variance)

# calculate the portfolio volatility
port_volatility = np.sqrt(port_variance)
print(port_volatility)

# annual portfolio return
portfolio_simple_annual_return = np.sum(returns.mean() * weights) * 252
print(portfolio_simple_annual_return)

# show the expected annual return , volatility(risk) and variance
percent_var = str(round(port_variance , 2) * 100) + '%'
percent_vols = str(round(port_volatility , 2) * 100) + '%'
percent_ret = str(round(portfolio_simple_annual_return , 2) * 100) + '%'

# Higher return lower risk
print("Expected annual return: " + percent_ret)
print("Annual risk: " + percent_vols)
print("Annual Variance: " + percent_var)

# portfolio Optimizations

# calculate the expected returns and annualized simple covariance matrix of asset returns
mean_return = expected_returns.mean_historical_return(df)
sample_cov = risk_models.sample_cov(df)

# optimize the max sharpe ratio
ef = EfficientFrontier(mean_return , sample_cov)
weights = ef.max_sharpe()
cleaned_weights = ef.clean_weights()
print(cleaned_weights)

# portfolio performance
expected_return, volatlity ,sharpe_ratio= ef.portfolio_performance(verbose= True)
print("Expected returns: " , expected_return)
print("Volatility/ Risk: " , volatlity)
print("Sharpe Ratio: " , sharpe_ratio)

# get the discrete allocation for each stock
latest_prices = get_latest_prices(df)
weights = cleaned_weights

da = DiscreteAllocation(weights , latest_prices , total_portfolio_value= 15000)

allocation , leftover = da.lp_portfolio()
print("Discrete Allocation: " , allocation)
print("Funds Remaining: ${:.2f}".format(leftover))