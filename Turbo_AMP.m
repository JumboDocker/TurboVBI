function [Mu,NMSE]=Turbo_AMP(y,A,x,N,K,T,Ite_Max,sigma,phi,theta,p10,p01)



lambda=K/N;

%% initialize 
Mu = zeros(N,1);
%v_PRI(k)= (norm(y - F * x_PRI(:,k))^2 - T * sigma^2)/trace(F'*F); % from OAMP paper
v_ext=lambda*phi;
Z=y-A*Mu;

%% main iteration  
for it = 1:Ite_Max 

 %% Step1:linear estimation
 
 % for partial orthogonal
%  Theta=Mu+N/T*A'*Z;
%  C=N/T*(sigma^2+v_ext);
 % for normalized column matrix
 Theta=Mu+A'*Z;
 C=sigma^2+N/T*(v_ext);
 
PI_OUT= Supp_Est( Theta, C,theta,phi);% ,dimension:S*K

[lambda] = SPD_MC( PI_OUT, p01,p10 );
  
        [ Mu, VAR ] = CBG_Est(Theta, C, phi,theta,lambda); 
        [Onsag]=Derivative(Theta, C, phi,theta,lambda);%Onsager reaction term
%        Var_POST(it)=mean(VAR);
        v_ext=mean(VAR);
%         C(k)=S/T*(sigma^2+Var_POST(it,k));
         Z= y-A*Mu+Z/T*sum(Onsag);
       
  
%       MSE(it)= norm(x-Mu)^2/N;
       NMSE_bp_mea(it) = 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
       SE(it)=10*log10( sum(VAR)/norm(abs(x),'fro')^2);
%       fprintf('it = %d\n',it);

    
end
 NMSE=NMSE_bp_mea(Ite_Max);
end