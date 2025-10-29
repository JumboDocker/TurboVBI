function y=CalGd_std(tau,beta) 
% stardard LASSO
y=beta*(1+tau^2)+(1-beta)*(2*(1+tau^2)*qfunc(tau)-sqrt(2/pi)*tau*exp(-tau^2/2));
% Group LASSO: complex LASSO
%y=beta*(1+tau^2)+(1-beta)*(exp(-tau^2)-2*tau*sqrt(pi)*qfunc(sqrt(2)*tau));