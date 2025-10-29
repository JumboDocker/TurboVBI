function [Z,alpha_star,mu, Sigma]=VBI_algorithm(Y,A,Z, maxiter,alpha_star, mu, Sigma)
%input
    %maxiter  迭代次数
    % alpha_star 对应于 非零元素的 precision
    % mu      x的均值
    % Sigma   x的方差
    
%output
    %Z  Z的第一列与P的意义相同，第二列等于 1-P
    
    

alpha_all=100;   %   对应于 零元素的 precision

[T,N]=size(A);
a=0.0001;b=0.0001; 
converged = false;
% % Z=ones(N,2)/2;
Z(:,1)=ones(N,1);
Z(:,2)=zeros(N,1);

%b=16; a=16;

Phi=A;
iter=1;

while ~converged
   mu_old=mu;
    %update for alpha0
    resid=Y-Phi*mu;
    term2=sum(diag(Phi* Sigma*Phi'));
    alpha0=( T + a )/( b +  norm(resid, 'fro')^2  +   real(term2) );
               
    %update for x                 
  %  diag_inv= diag(   1./  ( alpha_all*Z(:,2)   + alpha_star.*Z(:,1) )          );
    diag_inv= diag( (1/alpha_all)*Z(:,2)+(1./alpha_star).*Z(:,1)      );
    
    
    Phi_delta = Phi * diag_inv;
    V_temp= 1/alpha0*eye(T) + Phi_delta * Phi';
    Sigma = diag_inv -Phi_delta' * (V_temp \Phi_delta);
    mu = alpha0 * Sigma * Phi' * Y;   
    
    %update for alpha^*
    mu2=abs(mu.*mu);
    sigma2= real(   diag( Sigma)  );
    xx=mu2+ sigma2;        
    alpha_star=  (a + 1)  ./   (  b+  xx );
    ln_alpha_star=   psi((a + 1) )   -log( (  b+  xx ));
    
    % update for Z           
    %temp= log(alpha_star)-log(alpha_all)  -(alpha_star-alpha_all).* xx; ;
    temp=ln_alpha_star-log(alpha_all)   -(alpha_star-alpha_all).* xx;
    
    
%    temp= temp   + log(P./(1-P))  ;% by DAI
    temp= temp   + log(Z(:,1)./Z(:,2))  ; %by LIAN
                
    Z(:,1)= 1./(1+  exp(-temp) );
    Z(:,2)=1-Z(:,1);

mu_new=mu;
norm(mu_old-mu_new);
   if iter >= maxiter
        converged = true;
   end
     iter = iter + 1;
    
end



%figure(1); plot(abs(mu))




