function [mu,NMSE]=VBI(Y,A,x,N,T,K,maxiter)

inner_iter=maxiter;


P=ones(N,1)/1000;  %stands for the possobility of non-zeros. 
x_supp=find(x);
for ii=1:K
    p1=rand(1)/2+0.5; 
    P(x_supp(ii),:)= [p1];
end


 P=ones(N,1);

%%%%%%%%%%%%%%%%  initializations
alpha_star=ones(N,1)/10;   
%alpha_star=1/phi*ones(N,1);

alpha0=1;     %noise presion
diag_inv=diag(1./alpha_star);
%diag_inv=eye(N);
Phi_delta = A * diag_inv;
V_temp= 1/alpha0*eye(T) + Phi_delta * A';
Sigma = diag_inv -Phi_delta' * (V_temp \Phi_delta);
mu = alpha0 * Sigma * A' * Y;  




%% VBI part 
for it=1:10
Z(:,1)=P;Z(:,2)=1-P;
[Z,alpha_star,mu, Sigma]=VBI_algorithm(Y,A,Z, 10, alpha_star, mu, Sigma);
NMSE_ave(it)= 20*log10(norm(abs(x - mu),'fro')/norm(abs(x),'fro'));
end
NMSE=NMSE_ave(end);
end
