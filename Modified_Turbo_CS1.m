function [x_POST,NMSE]=Modified_Turbo_CS(y,A,x,N,K,T,Ite_Max,sigma,phi,theta,p10,p01)



lambda=K/N;

%% initialize 
x_PRI= zeros(N,1);
v_PRI=phi*lambda;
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
 
 Sigma=v_PRI*eye(N)-v_PRI^2*A'*(v_PRI*A*A'+sigma^2*eye(T))^-1*A;
 x_POST=Sigma*(x_PRI/v_PRI+A'*y/sigma^2);
 
 v_POST=real(mean(diag(Sigma)));
 
 
 
  v_EXT=(1/v_POST-1/v_PRI)^-1;
  x_EXT=v_EXT*(x_POST/v_POST-x_PRI/v_PRI);
  v_EXT = min(1e11, max(1e-11, v_EXT));
 x_PRI = x_EXT;
 Var_PRI = v_EXT; 

 
 
 
  PI_OUT= Supp_Est( x_PRI, Var_PRI,theta,phi);% ,dimension:S*K
 [lambda] = SPD_MC( PI_OUT, p01,p10 );
%lambda=K/N;
 %%% colored noise 

[ x_POST, VAR ] = CBG_Est(x_PRI, Var_PRI, phi,theta,lambda);  
     
Var_POST = mean(VAR);
        Var_EXT = 1/(1/Var_POST-1/Var_PRI);
        x_EXT = Var_EXT/Var_POST * x_POST- Var_EXT/Var_PRI * x_PRI;

        x_PRI = x_EXT;
        v_PRI = Var_EXT;


       NMSE_bp_mea(it) = 20*log10(norm(abs(x - x_POST),'fro')/norm(abs(x),'fro'));
       SE(it)=10*log10( sum(VAR)/norm(abs(x),'fro')^2);
%       fprintf('it = %d\n',it);
end
 NMSE=NMSE_bp_mea(Ite_Max);
end

