clear;
K=10;N=100;M=30;
phi=1; theta=0;
lambda=K/N;

SNR_vec=[0:5:30];%10;
%SNR_vec=15;
Nsim=1;
for j=1:length(SNR_vec)
SNR=SNR_vec(j);
SNR=10;
for sim_index=1:Nsim


x=zeros(N,1);
% x_supp= randperm(N,K);
% x(x_supp)=1/sqrt(2)*( randn(K,1)+ 1i*randn(K,1));


gamma=0.1;
rouR01=gamma*lambda; % P(S_n+1=1|S_n=0)
rouR10=(1-lambda)*rouR01/lambda;
[x SR]=MC_BG_Gen_SU(N,K,phi,theta,rouR10,rouR01);
A = senMat_Gen( M, N, 'CGauss' ); %partial DFT matrix
 %A = senMat_Gen( M, N, 'pDFT' ); %partial DFT matrix
A= rand(M,N);
  %column normalize
c=3e8;f=7e9;lambda=c/f;
px=[0,0]; %user position 
pl=[-24,25];%BS position
pl_tilde=zeros(M,2); % antenna coordinate relative to antenna center
for m=1:M/2
    pl_tilde(m,:)=[0,lambda/4+lambda/2*(m-1)];
end
for m=M/2+1:M
   pl_tilde(m,:)=[0,-lambda/4-lambda/2*(m-M/2-1)];  
end
Q=N; %Grid number
PI=zeros(Q,2);% Grid coordinate
n=sqrt(Q); % side length
for i=1:n
 PI((i-1)*n+1:i*n,1)=[-2.5-(n/2-1)*5:5:2.5+(n/2-1)*5]; % grid size: 25m^2
 PI((i-1)*n+1:i*n,2)=2.5+(n/2-1)*5-5*(i-1);
end
Theta=zeros(Q,1);%corresponding angle
for i=1:Q
    Theta(i)=atan((PI(i,2)-pl(2))/(PI(i,1)-pl(1)))+pi*(PI(i,1)<pl(1));
end
ALOS=zeros(M,Q);%measurement matrix
for q=1:Q
    for m=1:M
        ALOS(m,q)=exp(2*pi*1j/lambda*pl_tilde(m,:)*[cos(Theta(q));sin(Theta(q))]);
    end
end
A=ALOS;
 for n=1:N
     A(:,n)=A(:,n)/norm(A(:,n));
 end
maxiter=20;
u=A*x;
sigmae = sqrt(norm(u(:))^2/M*10^(-SNR/10));% variance of noise
y= u + sigmae*(randn(size(u))+1i*randn(size(u)))/sqrt(2);


% initialize
P=ones(N,1)/1000;  %stands for the possobility of non-zeros.
x_supp=find(x);
for ii=1:K
    p1=rand(1)/2+0.5;
    P(x_supp(ii),:)= [p1];
end
P=zeros(1,N);
P(x_supp)=1;
P=K/N*ones(1,N);




Z=zeros(2,N);
Z(1,:)=P;Z(2,:)=1-P;
Mu=zeros(N,1);

% sigma0=0.06; sigma=phi;
% 
% for outiter=1:maxiter    
%     pi_in=Z;
%     converged=0;
%     iter=1;
%     while ~converged        
%         Sigma=(diag( (1/sigma0^2).*Z(2,:)+(1./sigma^2).*Z(1,:))+A'*A/sigmae^2)^-1;
%         %  Sigma=(diag( 1./(sigma0^2.*Z(2,:)+sigma^2.*Z(1,:)))+A'*A/sigmae^2)^-1;
%         Mu=Sigma*A'*y/sigmae^2;
%         
%         %    temp=(sigma^2)./(sigma0^2).*exp(-(abs(Mu).^2+abs(diag(Sigma)).^2)./sigma0^2+(abs(Mu).^2+abs(diag(Sigma)).^2)./sigma^2);
%         %    Z(1,:)=1./(1+temp);
%         %    Z(2,:)=1-Z(1,:);
%         S1=pi_in(1,:)'./sigma^2.*exp(-(abs(Mu).^2+(diag(Sigma)))/sigma^2);
%         S2=pi_in(2,:)'./sigma0^2.*exp(-(abs(Mu).^2+(diag(Sigma)))/sigma0^2);
%         Z(1,:)=S1./(S1+S2);
%         Z(2,:)=1-Z(1,:);
%         
%         NMSE_ave= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))
%         if iter >=10
%             converged = true;
%         end
%         iter = iter + 1;
%         
%     end
% %     Exp_S=Z(1,:);
% %     Z(1,x_supp)
% %     PI_OUT=pi_in(2,:).*Z(1,:)./(pi_in(1,:)+(1-2*pi_in(1,:)).*Z(1,:));
% %     %PI_OUT=Z(1,:);
% %     [PI_IN] = SPD_MC( PI_OUT', rouR01,rouR10 ); %support estimation
% %     Z(1,:)=PI_IN;Z(2,:)=1-PI_IN;
%     % Z=zeros(2,N);
%     % Z(1,x_supp)=1;Z(2,:)=1-Z(1,:);
%     NMSE_ave(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%     
% end

%% 1/sigma~gamma(a,b);1/sigma0~gamma(a0,b0)
b=1*ones(N,1);a=b./(K/N*phi).*ones(N,1);
a0=2*ones(N,1);
b0=0.01*ones(N,1);
Z=zeros(2,N);
Z(1,:)=P;Z(2,:)=1-P;
a0_tilde=a0;
b0_tilde=b0;
a_tilde=a;
b_tilde=b;

for outiter=1:maxiter 
    converged=0;
iter=1;
pi_in=Z;
a=a_tilde;
a0=a0_tilde;
b=b_tilde;
b0=b0_tilde;
while ~converged
    Sigma=(diag( a0_tilde./b0_tilde.*Z(2,:)'+(a_tilde./b_tilde).*Z(1,:)')+A'*A/sigmae^2)^-1;
    Mu=Sigma*A'*y/sigmae^2;
    S1=exp(psi(a_tilde)).*pi_in(1,:)'./b_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a_tilde./b_tilde);
    S2=exp(psi(a0_tilde)).*pi_in(2,:)'./b0_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a0_tilde./b0_tilde);
    Z(1,:)=S1./(S1+S2);
    Z(2,:)=1-Z(1,:);
    a_tilde=Z(1,:)'+a;
    b_tilde=Z(1,:)'.*(abs(Mu).^2+diag(Sigma))+b;
    a0_tilde=Z(2,:)'+a0;
    b0_tilde=Z(2,:)'.*(abs(Mu).^2+diag(Sigma))+b0;
    NMSE_ave(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
    if iter >=30
        converged = true;
    end
    iter = iter + 1;
    
end
    Exp_S=Z(1,:);
    Z(1,x_supp)
    PI_OUT=pi_in(2,:).*Z(1,:)./(pi_in(1,:)+(1-2*pi_in(1,:)).*Z(1,:));
    %PI_OUT=Z(1,:);
    [PI_IN] = SPD_MC( PI_OUT', rouR01,rouR10 ); %support estimation
    Z(1,:)=PI_IN;Z(2,:)=1-PI_IN;
    NMSE_ave_all(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))

end
NMSE_turbo(sim_index,j)=NMSE_ave_all(end);

%% 1/sigma~gamma(a,b);1/sigma0=100(constant)
% work bad
%% Normal VBI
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
    if iter >=30
        converged = true;
    end
    iter = iter + 1;
end
NMSE_VBI(sim_index,j)=NMSE_ave_vbi(end);
fprintf('========VBI==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE_VBI,1));

[Mu,NMSE3(sim_index,j)]=Turbo_AMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta,rouR10,rouR01);
fprintf('========Turbo-AMP==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE3,1));

%%%%%%%%%%%%%% AMP algorithm
[Mu,NMSE2(sim_index,j)]=AMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
fprintf('========AMP==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE2,1));
[NMSE4(sim_index,j),S]=LASSO_my(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
S(x_supp)
fprintf('========LASSO==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE4,1));
end
end
mean(NMSE_turbo,1)
mean(NMSE_VBI,1)
mean(NMSE3,1)
mean(NMSE4,1)