function [x_POST,NMSE]=Modified_Turbo_CS(y,A,x,N,K,T,Ite_Max,sigma,phi,theta,p10,p01)



lambda=K/N;

%% initialize 
x_PRI= zeros(N,1);
v_PRI=phi*lambda*eye(N);
%v_PRI=1;
x_POST=zeros(size(x_PRI));
x_EXT=zeros(size(x_PRI));
v_POST=zeros(size(v_PRI));
v_EXT=zeros(size(v_PRI));
Var_PRI=zeros(size(v_PRI));
Var_POST=zeros(size(v_PRI));
Var_EXT=zeros(size(v_PRI));

%[u,D,v]=svd(A);

%% main iteration  
for it = 1:Ite_Max 


 %% Step1:linear estimation

 %x_POST=x_PRI+v_PRI/(v_PRI+sigma^2)*A'*(y-A*x_PRI);
% v_POST=v_PRI-T/N*(v_PRI)^2/(v_PRI+sigma^2);
 
% v_POST=v_PRI-v_PRI^2*A'*(v_PRI*A*A'+sigma^2*eye(T))^-1*A;
 v_POST=v_PRI-v_PRI*A'*(sigma^2*eye(T)+A*v_PRI*A')^-1*A*v_PRI;
% v_POST=real(v_POST);
 x_POST=v_POST*(v_PRI^-1*x_PRI+A'*y/sigma^2);
 v_POST=real(diag(diag(v_POST)));
 %v_POST=real(mean(diag(Sigma)));
 v_POST = min(1e11, max(1e-11, v_POST));
 
 v_EXT=(v_POST^-1-v_PRI^-1)^-1; % N*N
 v_EXT = min(1e11, max(1e-11, v_EXT));
 x_EXT=v_EXT*(v_POST^-1*x_POST-(v_PRI)^-1*x_PRI);
 
 

 % v_EXT=(1./v_POST-1./v_PRI).^-1;
 % x_EXT=v_EXT*(x_POST./v_POST-x_PRI./v_PRI);

 x_PRI = x_EXT;
 Var_PRI = v_EXT; 

 
 
 
  PI_OUT= Supp_Est( x_PRI, diag(Var_PRI),theta,phi);% ,dimension:S*K
 [lambda] = SPD_MC( PI_OUT, p01,p10 );

%lambda=K/N;
 %%% colored noise
%  A_tilde=Var_PRI^(-1/2);
%  y_tilde=Var_PRI^(-1/2)*x_PRI;
% C_S=zeros(N,1); % column sum
%  for i=1:N
%      C_S(i)=norm(A_tilde(:,i))^2;
%  end
%  
%  Mu=zeros(N,1); Z=y_tilde; CI=100*phi*ones(N,1);
%  for inner=1:10
%  Theta=A_tilde'*Z./C_S+Mu;
%  [ Mu, VAR ] = CBG_Est(Theta, CI, phi,theta,lambda); 
%  C=1+1/N*sum(C_S.*VAR); %% approximation
%  CI=C*ones(N,1)./C_S;
% [Onsag]=Derivative(Theta, CI, phi,theta,lambda);%Onsager reaction term
%  Z=y_tilde-A_tilde*Mu+Z/N*sum(Onsag);
%  end

%x_POST=Mu;  
 

[ x_POST, VAR ] = CBG_Est(x_PRI, diag(Var_PRI), phi,theta,lambda); 


Var_POST=diag(VAR);  
%Var_POST = mean(VAR);
        Var_EXT = (Var_POST^-1-Var_PRI^-1)^-1;
        x_EXT = Var_EXT/Var_POST * x_POST- Var_EXT/Var_PRI * x_PRI;

        x_PRI = x_EXT;
        v_PRI = Var_EXT;


       NMSE_bp_mea(it) = 20*log10(norm(abs(x - x_POST),'fro')/norm(abs(x),'fro'));
       SE(it)=10*log10( sum(VAR)/norm(abs(x),'fro')^2);
%       fprintf('it = %d\n',it);
end
 NMSE=NMSE_bp_mea(Ite_Max);
end

