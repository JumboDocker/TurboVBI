function [NMSE x_supp]=LASSO_my(y,A,x,N,K,T,maxiter,sigma,phi,theta)
delta=T/N;
rou=K/N;
alf=0.75;
tau0=alf*sqrt(log(1/rou));
B=-1;b=-10^-6;
% taustar=fmincon(@(tau)CalGd_std(tau,rou),tau0,B,b);
% Gstar=CalGd_std(taustar,rou);
% lambdastar=taustar*sqrt(N*(delta-Gstar));
lambdastar=0.1;

   cvx_begin quiet
        variable x_hat(N,1) complex;
            minimize(1/2*quad_form(A*x_hat-y,eye(T))+lambdastar*sigma*sum(abs(x_hat)));%norm(w(:,k));
    cvx_end
 sup=find(abs(x_hat)>0.1*max(abs(x_hat)));
 x_supp=zeros(1,N);
 x_supp(sup)=1;
 NMSE= 20*log10(norm(abs(x - x_hat),'fro')/norm(abs(x),'fro'));  
end