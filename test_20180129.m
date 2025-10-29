
clear;
close all;

%y=A*x+n;
%y  T*1
%A  T*N
%x  N*1
%n  T*1

T=40;
N=100;
K=10;
SNR=20;
  
maxiter=50;




Nsim=20;
for iter=1:Nsim
%% generate signal
phi=1; theta=0;
lambda=K/N;
gamma=0.5;
rouR01=gamma*lambda; % P(S_n+1=1|S_n=0)
rouR10=(1-lambda)*rouR01/lambda;
[x SR]=MC_BG_Gen_SU(N,K,phi,theta,rouR10,rouR01);
% x=zeros(N,1);
% x_supp= randperm(N,K);
% x(x_supp)=1/sqrt(2)*( randn(K,1)+ 1i*randn(K,1));



c=3e8;
f=7e9;
lambda=c/f;
px=[0,0]; %user position
pl=[-25,25];%BS position
M=T;%Antenna number
pl_tilde=zeros(M,2); % antenna coordinate relative to antenna center
for m=1:M/2
    pl_tilde(m,:)=[0,lambda/4+lambda/2*(m-1)];
end
for m=M/2+1:M
   pl_tilde(m,:)=[0,-lambda/4-lambda/2*(m-M/2-1)];  
end

% Theta_tilde=[0:2*pi/M:2*pi];
% for m=1:M
%     pl_tilde(m,:)=[cos(Theta_tilde(m)) sin(Theta_tilde(m))];
% end
%pl_tilde=sort(pl_tilde,1,'descend');%coordinate of antennas
Q=100; %Grid number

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
% ang=[-pi/2:0.01:pi/2];
% Theta=ang(1:Q);

ALOS=zeros(M,Q);%measurement matrix
for q=1:Q
    for m=1:M
        ALOS(m,q)=exp(2*pi*1j/lambda*pl_tilde(m,:)*[cos(Theta(q));sin(Theta(q))]);
    end
end
%ALOS=ALOS/sqrt(Q);


F=1/sqrt(2)*(randn(T,T)+1j*randn(T,T));
A=ALOS;

% A = senMat_Gen( T, N, 'CGauss' ); %partial DFT matrix
% A = senMat_Gen( T, N, 'pDFT' ); %partial DFT matrix
% A= 2*rand(T,N);
  %column normalize
 for n=1:N
     A(:,n)=A(:,n)/norm(A(:,n));
 end
% u = A * x;
% sigma = sqrt(norm(u(:))^2/T*10^(-SNR/10));% variance of noise
% y = u + sigma*(randn(size(u))+1i*randn(size(u)))/sqrt(2);



%% transfer to VBI model
% Prof.Dai
   Pow=sqrt((   10.^(SNR/10)   )/2);  
%        A_temp=(randn(T,N-8)+ 1i*randn(T,N-8));
%        A=[A_temp repmat(A_temp(:,1:2),1,4)];
%       A=[A_temp A_temp(:,1:8)];     
%      %column normalize
%     for n=1:N
%         A(:,n)=A(:,n)/norm(A(:,n));
%     end


%A=A*10;
% x=zeros(N,1);
% x_supp= randperm(N,K);
% x(x_supp)=1/sqrt(2)*( randn(K,1)+ 1i*randn(K,1));

     n=1/sqrt(2)*( randn(T,1)+ 1i*randn(T,1));
%      x_vbi=x;
%      A_vbi=A*Pow;
     A_vbi=A;x_vbi=Pow*x;
     Y=A_vbi*x_vbi+ n;
%  
 sigma=1/Pow;
 y=A*x+n*sigma;
%  Y=y/sigma;
%  x_vbi=x/sigma;    
    
    
    
[Mu,NMSE(iter)]=VBI(Y,A_vbi,x_vbi,N,T,K,maxiter);
fprintf('========VBI==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE(1:iter)));
[NMSE(iter)]=LASSO_my(y,A,x,N,K,T,maxiter,sigma,phi,theta);
fprintf('========LASSO==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE(1:iter)));    
%%%%%%%%%%%%%%% Turbo-VBI algorithm
% [Mu,NMSE1(iter)]=Turbo_VBI(Y,A,x_vbi,N,T,K,maxiter,rouR10,rouR01,theta,Pow^2);
% fprintf('========Turbo-VBI==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE1(1:iter)));

%%%%%%%%%%%%%% AMP algorithm
[Mu,NMSE2(iter)]=AMP(y,A,x,N,K,T,maxiter,sigma,phi,theta);
fprintf('========AMP==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE2(1:iter)));
%%%%%%%%%%%%% Turbo AMP
[Mu,NMSE3(iter)]=Turbo_AMP(y,A,x,N,K,T,maxiter,sigma,phi,theta,rouR10,rouR01);
fprintf('========Turbo-AMP==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE3(1:iter)));

% %%%%%%%%%%%% OAMP algorithm
% [Mu,NMSE4(iter)]=OAMP(y,A,x,N,K,T,maxiter,sigma,phi,theta);
% fprintf('========OAMP==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE4(1:iter)));
% %%%%%%%%%%%%%%Turbo-AMP
% [Mu,NMSE5(iter)]=Turbo_OAMP(y,A,x,N,K,T,maxiter,sigma,phi,theta,rouR10,rouR01);
% fprintf('========Turbo-OAMP==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE5(1:iter)));

%%%%%%%%%%% Turbo-CS-allMeasurementMatrix
[Mu,NMSE6(iter)]=Modified_Turbo_CS1(y,A,x,N,K,T,maxiter,sigma,phi,theta,rouR10,rouR01);
fprintf('========Turbo-CS-allMeasurementMatrix==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE6(iter)));
% [Mu,NMSE7(iter)]=Modified_Turbo_CS(y,A,x,N,K,T,maxiter,sigma,phi,theta,rouR10,rouR01);
% fprintf('========Turbo-CS-allMeasurementMatrix==========\n');
% fprintf('NMSE = %fdB\n',(NMSE7(iter)));
end