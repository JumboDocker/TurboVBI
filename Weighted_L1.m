function [NMSE_WeightL1]=Weighted_L1(y,A,x,N,K,M,maxiter,sigmae,phi,theta)

% initialization
Mu=ones(N,1);
b=0.001;a=b*sqrt(2/(K/N*phi));
iter=1;converged=0;
while ~converged
lambda=(a+1)./(b+abs(Mu));
   cvx_begin quiet
        variable x_hat(N,1) complex;
            minimize(1/sigmae^2*quad_form(A*x_hat-y,eye(M))+sum(lambda.*abs(x_hat)));%norm(w(:,k));
    cvx_end
    
    Mu=x_hat;
    NMSE_ave_wei(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
    if iter >=maxiter
        converged = true;
    end
    iter = iter + 1;
end
NMSE_WeightL1=NMSE_ave_wei(end);
