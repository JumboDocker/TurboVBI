function [NMSE_ave_TurboVBI,Mu,Z] = VBIForTest(N,A,sigmae,y,x,pi_in,PI_IN,a,a0,b,b0,iter)
%VBIFORTEST 用于12.20m文件“VBI12_20test_Reweight_L1”
converged=0;
Z = pi_in;
a_tilde=pi_in(1,:)'.*a+pi_in(2,:)'.*a0;
b_tilde=pi_in(1,:)'.*b+pi_in(2,:)'.*b0;
Mu_last = ones(N,1);

while ~converged
    LAMBDA=a_tilde./b_tilde;
    Sigma=(diag(LAMBDA)+A'*A/sigmae^2)^-1;
    Mu=Sigma*A'*y/sigmae^2; 
    
    20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))
    error = norm(Mu-Mu_last);
    Mu_last = Mu;
    
    a_tilde=Z(1,:)'.*a+Z(2,:)'.*a0+1;
    b_tilde=(abs(Mu).^2+diag(Sigma))+Z(1,:)'.*b+Z(2,:)'.*b0;


S1=PI_IN.*b.^a./gamma(a).*exp((a-1).*(psi(a_tilde)-log(b_tilde))-b.*a_tilde./b_tilde);
S2=(ones(N,1)-PI_IN).*b0.^a0./gamma(a0).*exp((a0-1).*(psi(a_tilde)-log(b_tilde))-b0.*a_tilde./b_tilde);
Z(1,:)=S1./(S1+S2);
Z(2,:)=1-Z(1,:);


    NMSE_ave_TurboVBI(iter)= norm(abs(x - Mu),'fro')^2/norm(abs(x),'fro')^2;

     if (iter >=50||error<1e-5)
         converged = true;
     end
    iter = iter + 1;
    
end
end

