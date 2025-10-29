function [mu,NMSE]=Turbo_VBI(Y,A,x,N,T,K,maxiter,p10,p01,theta,phi)

inner_iter=5;
maxiter=20;

% P=ones(N,1)/1000;  %stands for the possobility of non-zeros. 
% x_supp=find(x);
% for ii=1:K
%     p1=rand(1)/2+0.5; 
%     P(x_supp(ii),:)= [p1];
% end


P=K/N*ones(N,1);

%%%%%%%%%%%%%%%%  initializations
alpha_star=ones(N,1)/10;  
alpha_star=1/phi*ones(N,1);


alpha0=1;     %noise presion
diag_inv=diag(1./alpha_star);
%diag_inv=eye(N);
Phi_delta = A * diag_inv;
V_temp= 1/alpha0*eye(T) + Phi_delta * A';
Sigma = diag_inv -Phi_delta' * (V_temp \Phi_delta);
mu = alpha0 * Sigma * A' * Y;  

Z(:,1)=P;Z(:,2)=1-P;


for it=1:maxiter

%% VBI part 

pi_in=Z;

[Z,alpha_star,mu, Sigma]=VBI_algorithm(Y,A,Z, inner_iter,alpha_star, mu, Sigma);

% x_PRI=mu;
% Var_PRI=mean(diag(Sigma));
% phi=alpha_star(1);
% PI_OUT= Supp_Est( x_PRI, Var_PRI,0,phi);% ,dimension:S*K
% [lambda] = SPD_MC( PI_OUT, p01,p10 );
% lambda=real(lambda);
% [ x_POST, VAR ] = CBG_Est(x_PRI, Var_PRI, phi,theta,lambda);  
%      
% Var_POST = mean(VAR);
%         Var_EXT = 1/(1/Var_POST-1/Var_PRI);
%         x_EXT = Var_EXT/Var_POST * x_POST- Var_EXT/Var_PRI * x_PRI;
% 
%         mu = x_EXT;
%         Sigma = diag(Var_EXT*ones(N,1));
% 

%% extrinsic information
%   PI_IN= Supp_Est(mu, diag(Sigma),theta,phi);
%   PI_OUT=real(PI_IN);


   PI_OUT=pi_in(:,2).*Z(:,1)./(pi_in(:,1)+(1-2*pi_in(:,1)).*Z(:,1));
% % PI_OUT=Z(:,1); 
%  %% support estimation
  [PI_IN] = SPD_MC( PI_OUT, p01,p10 );
 Z(:,1)=PI_IN; Z(:,2)=1-PI_IN;
NMSE_bp_mea(it) = 20*log10(norm(abs(x - mu),'fro')/norm(abs(x),'fro'));

%NMSE_bp_mea(it) = 20*log10(norm(abs(x - x_POST),'fro')/norm(abs(x),'fro'));
end
NMSE=NMSE_bp_mea(end);

end
