function [NMSE_VBI]=Normal_VBI(y,A,x,N,K,M,maxiter,sigmae,phi,theta)
a=0.001*ones(N,1);b=0.001*ones(N,1);
a_tilde=a;
b_tilde=b;
converged=0;
iter=1;
while ~converged
    Sigma=(diag(a_tilde./b_tilde)+A'*A/sigmae^2)^-1;
    Mu=Sigma*A'*y/sigmae^2;
    a_tilde=1+a;
    b_tilde=(abs(Mu).^2+diag(Sigma))+b;
    NMSE_ave_vbi(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
    if iter >=maxiter
        converged = true;
    end
    iter = iter + 1;
end
NMSE_VBI=NMSE_ave_vbi(end);
