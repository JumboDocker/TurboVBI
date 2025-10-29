function [x_POST,NMSE]=Turbo_OAMP(y,A,x,N,K,T,Ite_Max,sigma,phi,theta,p10,p01)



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

%% main iteration  
for it = 1:Ite_Max 


 %% Step1:linear estimation

 x_POST=x_PRI+v_PRI/(v_PRI+sigma^2)*A'*(y-A*x_PRI);
 v_POST=v_PRI-T/N*(v_PRI)^2/(v_PRI+sigma^2);
 v_EXT=(1/v_POST-1/v_PRI)^-1;
 x_EXT=v_EXT*(x_POST/v_POST-x_PRI/v_PRI);
 v_EXT = min(1e11, max(1e-11, v_EXT));
 x_PRI = x_EXT;
 Var_PRI = v_EXT; 
 
PI_OUT= Supp_Est( x_PRI, Var_PRI,theta,phi);% ,dimension:S*K
[lambda] = SPD_MC( PI_OUT, p01,p10 );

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

