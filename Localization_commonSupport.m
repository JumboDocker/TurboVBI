clc;
clear all;
K=1;N=100;M=64;phi=1; theta=0;Pilot=1;maxiter=20;
% SNR=20;
% SR1_sup=50;
% load x_Locali.mat; 
% load P.mat;
% load y_Locali.mat; 
% load alpha_Locali.mat; 

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% Grid
Q=N; %Grid number
PI=zeros(Q,2);% Grid coordinate
n=sqrt(Q); % side length
% for i=1:n
%  PI((i-1)*n+1:i*n,1)=[-0.5-(n/2-1)*1:1:0.5+(n/2-1)*1]; % grid size: 25m^2
%  PI((i-1)*n+1:i*n,2)=0.5+(n/2-1)*1-1*(i-1);
% end
% for i=1:n
%  PI((i-1)*n+1:i*n,1)=[-2.5-(n/2-1)*5:5:2.5+(n/2-1)*5]; % grid size: 25m^2
%  PI((i-1)*n+1:i*n,2)=2.5+(n/2-1)*5-5*(i-1);
% end

for i=1:n
 PI((i-1)*n+1:i*n,1)=[-1-(n/2-1)*2:2:1+(n/2-1)*2]; % grid size: 25m^2
 PI((i-1)*n+1:i*n,2)=1+(n/2-1)*2-2*(i-1);
end

% X1=-22.5:5:22.5;
% X2=-22.5:5:22.5;

muX=PI(44,:);
sigmaX=diag([1 1]);
alpha=mvnpdf(PI,muX,sigmaX);

%alpha = reshape(alpha,length(X2),length(X1));

%surf(X1,X2,alpha);

% mu = [22.5 2.5]; Sigma = [2 2]; 
% X=[7.5 2.5;12.5 2.5;17.5 2.5;22.5 2.5;-22.5 -2.5;-17.5 -2.5;-12.5 -2.5];
% alpha=sum(normpdf(X,mu,Sigma),2);
%alpha=[0.03 0.03 0.03 0.82 0.03 0.03 0.03];
for SNR=5:5:25
for times=1:150
% P_support=rand(1,10);y=sum(P_support);P_support=P_support/y;
alpha=alpha/sum(alpha);
% alpha = reshape(alpha,length(X2),length(X1));
% 
% surf(X1,X2,alpha);

SR1_sup=randsrc(1,1,[1:N;alpha.']);
SR1=[zeros(1,SR1_sup-1) 1 zeros(1,100-SR1_sup)];
[x1]=MC_BG_Gen_SU1(N,K,phi,theta,SR1,Pilot);
% [x2]=[x1];
% [x3]=[x1];
% [x4]=[x1];
[x2]=MC_BG_Gen_SU1(N,K,phi,theta,SR1,Pilot);
[x3]=MC_BG_Gen_SU1(N,K,phi,theta,SR1,Pilot);
[x4]=MC_BG_Gen_SU1(N,K,phi,theta,SR1,Pilot);
x=[x1(:);x2(:);x3(:);x4(:)];
% save('x_Locali','x')
x_len=length(x);
x1=x(1:x_len/4);x2=x(x_len/4+1:x_len/2);
x3=x(x_len/2+1:3*x_len/4);x4=x(3*x_len/4+1:x_len);
c=3e8;f=7e9;lambda=c/f;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% BS Position
% pl1=[-50,50];%BS1 position
pl1=[-25,25];%BS1 position
pl_tilde1=zeros(M,2); % antenna coordinate relative to antenna center
for m=1:M/2
    pl_tilde1(m,:)=[0.7071*lambda/2*(m-1),0.7071*lambda/2*(m-1)];
end
for m=M/2+1:M
   pl_tilde1(m,:)=[0.7071*(-lambda/2)*(m-M/2-1),0.7071*(-lambda/2)*(m-M/2-1)];  
end
BS1_array1=(pl1(1)*ones(M,1)+pl_tilde1(:,1)).';
BS1_array2=(pl1(2)*ones(M,1)+pl_tilde1(:,2)).';

% pl2=[-50,-50];%BS2 position
pl2=[-25,-25];%BS2 position
pl_tilde2=zeros(M,2); % antenna coordinate relative to antenna center
for m=1:M/2
    pl_tilde2(m,:)=[-0.7071*lambda/2*(m-1),0.7071*lambda/2*(m-1)];
end
for m=M/2+1:M
   pl_tilde2(m,:)=[0.7071*(lambda/2)*(m-M/2-1),-0.7071*(lambda/2)*(m-M/2-1)];  
end
BS2_array1=(pl2(1)*ones(M,1)+pl_tilde2(:,1)).';
BS2_array2=(pl2(2)*ones(M,1)+pl_tilde2(:,2)).';

% pl3=[50,-50];%BS3 position
pl3=[25,-25];%BS3 position
pl_tilde3=zeros(M,2); % antenna coordinate relative to antenna center
for m=1:M/2
    pl_tilde3(m,:)=[-0.7071*lambda/2*(m-1),-0.7071*lambda/2*(m-1)];
end
for m=M/2+1:M
   pl_tilde3(m,:)=[0.7071*(lambda/2)*(m-M/2-1),0.7071*(lambda/2)*(m-M/2-1)];  
end
BS3_array1=(pl3(1)*ones(M,1)+pl_tilde3(:,1)).';
BS3_array2=(pl3(2)*ones(M,1)+pl_tilde3(:,2)).';

% pl4=[50,50];%BS4 position
pl4=[25,25];%BS4 position
pl_tilde4=zeros(M,2); % antenna coordinate relative to antenna center
for m=1:M/2
    pl_tilde4(m,:)=[-0.7071*lambda/2*(m-1),0.7071*lambda/2*(m-1)];
end
for m=M/2+1:M
   pl_tilde4(m,:)=[0.7071*(lambda/2)*(m-M/2-1),0.7071*(-lambda/2)*(m-M/2-1)];  
end
BS4_array1=(pl4(1)*ones(M,1)+pl_tilde4(:,1)).';
BS4_array2=(pl4(2)*ones(M,1)+pl_tilde4(:,2)).';

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%corresponding angle
Theta1=zeros(Q,1);%corresponding angle1
for i=1:Q
    Theta1(i)=atan((PI(i,2)-pl1(2))/(PI(i,1)-pl1(1)))+pi*(PI(i,1)<pl1(1));
end
ALOS1=zeros(M,Q);%measurement matrix
for q=1:Q
    for m=1:M
        ALOS1(m,q)=exp(2*pi*1j/lambda*pl_tilde1(m,:)*[cos(Theta1(q));sin(Theta1(q))]);
    end
end
 for m=1:M
     ALOS1(m,:)=ALOS1(m,:)/norm(ALOS1(m,:));
 end

Theta2=zeros(Q,1);%corresponding angle
for i=1:Q
    Theta2(i)=atan((PI(i,2)-pl2(2))/(PI(i,1)-pl2(1)))+pi*(PI(i,1)<pl2(1));
end
ALOS2=zeros(M,Q);%measurement matrix
for q=1:Q
    for m=1:M
        ALOS2(m,q)=exp(2*pi*1j/lambda*pl_tilde2(m,:)*[cos(Theta2(q));sin(Theta2(q))]);
    end
end
 for m=1:M
     ALOS2(m,:)=ALOS2(m,:)/norm(ALOS2(m,:));
 end

Theta3=zeros(Q,1);%corresponding angle
for i=1:Q
    Theta3(i)=atan((PI(i,2)-pl3(2))/(PI(i,1)-pl3(1)))+pi*(PI(i,1)<pl3(1));
end
ALOS3=zeros(M,Q);%measurement matrix
for q=1:Q
    for m=1:M
        ALOS3(m,q)=exp(2*pi*1j/lambda*pl_tilde3(m,:)*[cos(Theta3(q));sin(Theta3(q))]);
    end
end
 for m=1:M
     ALOS3(m,:)=ALOS3(m,:)/norm(ALOS3(m,:));
 end

Theta4=zeros(Q,1);%corresponding angle
for i=1:Q
    Theta4(i)=atan((PI(i,2)-pl4(2))/(PI(i,1)-pl4(1)))+pi*(PI(i,1)<pl4(1));
end
ALOS4=zeros(M,Q);%measurement matrix
for q=1:Q
    for m=1:M
        ALOS4(m,q)=exp(2*pi*1j/lambda*pl_tilde4(m,:)*[cos(Theta4(q));sin(Theta4(q))]);
    end
end
 for m=1:M
     ALOS4(m,:)=ALOS4(m,:)/norm(ALOS4(m,:));
 end
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
stem(-25,25)
hold on
stem(BS1_array1,BS1_array2);
hold on
stem(-25,-25)
hold on
stem(BS2_array1,BS2_array2);
stem(25,-25)
hold on
stem(BS3_array1,BS3_array2);
hold on
stem(25,25)
hold on
stem(BS4_array1,BS4_array2);
hold on
stem(PI(:,1)',PI(:,2)')
hold on
stem(PI(:,1)',Theta1')


for l1=1:Pilot
   u1(:,l1)=ALOS1* x(1:x_len/4);  
end

for l1=1:Pilot
   u2(:,l1)=ALOS2* x(x_len/4+1:x_len/2);  
end

for l1=1:Pilot
   u3(:,l1)=ALOS3* x(x_len/2+1:3*x_len/4);  
end

for l1=1:Pilot
   u4(:,l1)=ALOS4* x(3*x_len/4+1:x_len);  
end

u=[u1;u2;u3;u4];

sigmae = sqrt(norm(u(:))^2/length(u)*10^(-SNR/10));% variance of noise
y= u + sigmae*(randn(size(u))+1i*randn(size(u)))/sqrt(2);
y_len=length(y);
y1=y(1:y_len/4);
y2=y(y_len/4+1:y_len/2);
y3=y(y_len/2+1:3*y_len/4);
y4=y(3*y_len/4+1:y_len);

wn=y-u;
% save('y_Locali','y') 
A=zeros(4*M,400);
for aa=1:Pilot
    A(1+M*(aa-1):M+(aa-1)*M,1+100*(aa-1):100+(aa-1)*100)=ALOS1;
end
for aa=Pilot+1:2*Pilot
    A(1+M*(aa-1):M+(aa-1)*M,1+100*(aa-1):100+(aa-1)*100)=ALOS2;
end
for aa=2*Pilot+1:3*Pilot
    A(1+M*(aa-1):M+(aa-1)*M,1+100*(aa-1):100+(aa-1)*100)=ALOS3;
end
for aa=3*Pilot+1:4*Pilot
    A(1+M*(aa-1):M+(aa-1)*M,1+100*(aa-1):100+(aa-1)*100)=ALOS4;
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[ x_Lasso ] = cvxlocalization( A, y ,sigmae);
NMSE_L1(SNR,times)= (norm(abs(x - x_Lasso),'fro')/norm(abs(x),'fro'))^2;
display(['L1min: ',num2str(NMSE_L1(SNR,times))]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
P=K/N*ones(N,1);
% P=alpha.';%[zeros(1,46) alpha zeros(1,47)];
% save('P','P');
Z_BS=zeros(2,N);Z_BS(1,:)=K/N*ones(N,1);Z_BS(2,:)=1-K/N*ones(N,1);

b_BS1=1*ones(N,1);a_BS1=b_BS1./(phi).*ones(N,1);a0_BS1=1.0*ones(N,1);b0_BS1=0.00001*ones(N,1);

b_BS2=1*ones(N,1);a_BS2=b_BS2./(phi).*ones(N,1);a0_BS2=1.0*ones(N,1);b0_BS2=0.00001*ones(N,1);

b_BS3=1*ones(N,1);a_BS3=b_BS3./(phi).*ones(N,1);a0_BS3=1.0*ones(N,1);b0_BS3=0.00001*ones(N,1);

b_BS4=1*ones(N,1);a_BS4=b_BS4./(phi).*ones(N,1);a0_BS4=1.0*ones(N,1);b0_BS4=0.00001*ones(N,1);

pi_in=Z_BS;

converged=0;
iter=1;
a_tilde1=pi_in(1,:)'.*a_BS1+pi_in(2,:)'.*a0_BS1;
b_tilde1=pi_in(1,:)'.*b_BS1+pi_in(2,:)'.*b0_BS1;
a_tilde2=pi_in(1,:)'.*a_BS2+pi_in(2,:)'.*a0_BS2;
b_tilde2=pi_in(1,:)'.*b_BS2+pi_in(2,:)'.*b0_BS2;
a_tilde3=pi_in(1,:)'.*a_BS3+pi_in(2,:)'.*a0_BS3;
b_tilde3=pi_in(1,:)'.*b_BS3+pi_in(2,:)'.*b0_BS3;
a_tilde4=pi_in(1,:)'.*a_BS4+pi_in(2,:)'.*a0_BS4;
b_tilde4=pi_in(1,:)'.*b_BS4+pi_in(2,:)'.*b0_BS4;
pi_in(1,:)=P;pi_in(2,:)=1-P;
while ~converged
LAMBDA1=a_tilde1./b_tilde1;
Sigma1=(diag(LAMBDA1)+ALOS1'*ALOS1/sigmae^2)^-1;
Mu1=Sigma1*ALOS1'*y1/sigmae^2;

LAMBDA2=a_tilde2./b_tilde2;
Sigma2=(diag(LAMBDA2)+ALOS2'*ALOS2/sigmae^2)^-1;
Mu2=Sigma2*ALOS2'*y2/sigmae^2;

LAMBDA3=a_tilde3./b_tilde3;
Sigma3=(diag(LAMBDA3)+ALOS3'*ALOS3/sigmae^2)^-1;
Mu3=Sigma3*ALOS3'*y3/sigmae^2;

LAMBDA4=a_tilde4./b_tilde4;
Sigma4=(diag(LAMBDA4)+ALOS4'*ALOS4/sigmae^2)^-1;
Mu4=Sigma4*ALOS4'*y4/sigmae^2;

a_tilde1=Z_BS(1,:)'.*a_BS1+Z_BS(2,:)'.*a0_BS1+1;
b_tilde1=(abs(Mu1).^2+diag(Sigma1))+Z_BS(1,:)'.*b_BS1+Z_BS(2,:)'.*b0_BS1;

a_tilde2=Z_BS(1,:)'.*a_BS2+Z_BS(2,:)'.*a0_BS2+1;
b_tilde2=(abs(Mu2).^2+diag(Sigma2))+Z_BS(1,:)'.*b_BS2+Z_BS(2,:)'.*b0_BS2;

a_tilde3=Z_BS(1,:)'.*a_BS3+Z_BS(2,:)'.*a0_BS3+1;
b_tilde3=(abs(Mu3).^2+diag(Sigma3))+Z_BS(1,:)'.*b_BS3+Z_BS(2,:)'.*b0_BS3;

a_tilde4=Z_BS(1,:)'.*a_BS4+Z_BS(2,:)'.*a0_BS4+1;
b_tilde4=(abs(Mu4).^2+diag(Sigma4))+Z_BS(1,:)'.*b_BS4+Z_BS(2,:)'.*b0_BS4;

a_tilde_avg=(a_tilde1+a_tilde2+a_tilde3+a_tilde4)/4;
b_tilde_avg=(b_tilde1+b_tilde2+b_tilde3+b_tilde4)/4;
b_BS_avg=(b_BS1+b_BS2+b_BS3+b_BS4)/4;
a_BS_avg=(a_BS1+a_BS2+a_BS3+a_BS4)/4;
b0_BS_avg=(b0_BS1+b0_BS2+b0_BS3+b0_BS4)/4;
a0_BS_avg=(a0_BS1+a0_BS2+a0_BS3+a0_BS4)/4;
S1_BS=b_BS_avg.^a_BS_avg./gamma(a_BS_avg).*exp((a_BS_avg-1).*(psi(a_tilde_avg)...
      -log(b_tilde_avg))-b_BS_avg.*a_tilde_avg./b_tilde_avg);
S2_BS=b0_BS_avg.^a0_BS_avg./gamma(a0_BS_avg).*exp((a0_BS_avg-1).*(psi(a_tilde_avg)...
      -log(b_tilde_avg))-b0_BS_avg.*a_tilde_avg./b_tilde_avg);
S1=pi_in(1,:)'.*S1_BS;
S2=pi_in(2,:)'.*S2_BS;

Z_BS(1,:)=S1./(S1+S2);Z_BS(2,:)=1-Z_BS(1,:);

    if iter >=50
        converged = true;
    end
    iter = iter + 1;    
end

 NMSE_TurboVBI_CommonSupportH1(SNR,times)=norm([Mu1;Mu2;Mu3;Mu4]-x)^2/norm(x)^2;
 display(['Turbo VBI CommonSupport H1: ',num2str(NMSE_TurboVBI_CommonSupportH1(SNR,times))]);
 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%Turbo VBI new 
 %P=K/N*ones(N,1);
P=alpha.';%[zeros(1,46) alpha zeros(1,47)];
% save('P','P');
Z_BS=zeros(2,N);Z_BS(1,:)=K/N*ones(N,1);Z_BS(2,:)=1-K/N*ones(N,1);

b_BS1=1*ones(N,1);a_BS1=b_BS1./(phi).*ones(N,1);a0_BS1=1.0*ones(N,1);b0_BS1=0.00001*ones(N,1);

b_BS2=1*ones(N,1);a_BS2=b_BS2./(phi).*ones(N,1);a0_BS2=1.0*ones(N,1);b0_BS2=0.00001*ones(N,1);

b_BS3=1*ones(N,1);a_BS3=b_BS3./(phi).*ones(N,1);a0_BS3=1.0*ones(N,1);b0_BS3=0.00001*ones(N,1);

b_BS4=1*ones(N,1);a_BS4=b_BS4./(phi).*ones(N,1);a0_BS4=1.0*ones(N,1);b0_BS4=0.00001*ones(N,1);

pi_in=Z_BS;

converged=0;
iter=1;
a_tilde1=pi_in(1,:)'.*a_BS1+pi_in(2,:)'.*a0_BS1;
b_tilde1=pi_in(1,:)'.*b_BS1+pi_in(2,:)'.*b0_BS1;
a_tilde2=pi_in(1,:)'.*a_BS2+pi_in(2,:)'.*a0_BS2;
b_tilde2=pi_in(1,:)'.*b_BS2+pi_in(2,:)'.*b0_BS2;
a_tilde3=pi_in(1,:)'.*a_BS3+pi_in(2,:)'.*a0_BS3;
b_tilde3=pi_in(1,:)'.*b_BS3+pi_in(2,:)'.*b0_BS3;
a_tilde4=pi_in(1,:)'.*a_BS4+pi_in(2,:)'.*a0_BS4;
b_tilde4=pi_in(1,:)'.*b_BS4+pi_in(2,:)'.*b0_BS4;
pi_in(1,:)=P;pi_in(2,:)=1-P;
while ~converged
LAMBDA1=a_tilde1./b_tilde1;
Sigma1=(diag(LAMBDA1)+ALOS1'*ALOS1/sigmae^2)^-1;
Mu1=Sigma1*ALOS1'*y1/sigmae^2;

LAMBDA2=a_tilde2./b_tilde2;
Sigma2=(diag(LAMBDA2)+ALOS2'*ALOS2/sigmae^2)^-1;
Mu2=Sigma2*ALOS2'*y2/sigmae^2;

LAMBDA3=a_tilde3./b_tilde3;
Sigma3=(diag(LAMBDA3)+ALOS3'*ALOS3/sigmae^2)^-1;
Mu3=Sigma3*ALOS3'*y3/sigmae^2;

LAMBDA4=a_tilde4./b_tilde4;
Sigma4=(diag(LAMBDA4)+ALOS4'*ALOS4/sigmae^2)^-1;
Mu4=Sigma4*ALOS4'*y4/sigmae^2;

a_tilde1=Z_BS(1,:)'.*a_BS1+Z_BS(2,:)'.*a0_BS1+1;
b_tilde1=(abs(Mu1).^2+diag(Sigma1))+Z_BS(1,:)'.*b_BS1+Z_BS(2,:)'.*b0_BS1;

a_tilde2=Z_BS(1,:)'.*a_BS2+Z_BS(2,:)'.*a0_BS2+1;
b_tilde2=(abs(Mu2).^2+diag(Sigma2))+Z_BS(1,:)'.*b_BS2+Z_BS(2,:)'.*b0_BS2;

a_tilde3=Z_BS(1,:)'.*a_BS3+Z_BS(2,:)'.*a0_BS3+1;
b_tilde3=(abs(Mu3).^2+diag(Sigma3))+Z_BS(1,:)'.*b_BS3+Z_BS(2,:)'.*b0_BS3;

a_tilde4=Z_BS(1,:)'.*a_BS4+Z_BS(2,:)'.*a0_BS4+1;
b_tilde4=(abs(Mu4).^2+diag(Sigma4))+Z_BS(1,:)'.*b_BS4+Z_BS(2,:)'.*b0_BS4;

a_tilde_avg=(a_tilde1+a_tilde2+a_tilde3+a_tilde4)/4;
b_tilde_avg=(b_tilde1+b_tilde2+b_tilde3+b_tilde4)/4;
b_BS_avg=(b_BS1+b_BS2+b_BS3+b_BS4)/4;
a_BS_avg=(a_BS1+a_BS2+a_BS3+a_BS4)/4;
b0_BS_avg=(b0_BS1+b0_BS2+b0_BS3+b0_BS4)/4;
a0_BS_avg=(a0_BS1+a0_BS2+a0_BS3+a0_BS4)/4;
S1_BS=b_BS_avg.^a_BS_avg./gamma(a_BS_avg).*exp((a_BS_avg-1).*(psi(a_tilde_avg)...
      -log(b_tilde_avg))-b_BS_avg.*a_tilde_avg./b_tilde_avg);
S2_BS=b0_BS_avg.^a0_BS_avg./gamma(a0_BS_avg).*exp((a0_BS_avg-1).*(psi(a_tilde_avg)...
      -log(b_tilde_avg))-b0_BS_avg.*a_tilde_avg./b_tilde_avg);
S1=pi_in(1,:)'.*S1_BS;
S2=pi_in(2,:)'.*S2_BS;

Z_BS(1,:)=S1./(S1+S2);Z_BS(2,:)=1-Z_BS(1,:);

    if iter >=50
        converged = true;
    end
    iter = iter + 1;    
end

 NMSE_TurboVBI_CommonSupportH1_Gau(SNR,times)=norm([Mu1;Mu2;Mu3;Mu4]-x)^2/norm(x)^2;
 display(['Turbo VBI CommonSupport H1_Gau: ',num2str(NMSE_TurboVBI_CommonSupportH1_Gau(SNR,times))]);
%  if NMSE_TurboVBI_CommonSupportH1_Gau(SNR,times) > NMSE_L1(SNR,times)
%      disp('abnormal');
%  end;
     

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%Turbo VBI new 
P=K/N*ones(N,1);
%P=alpha.';%[zeros(1,46) alpha zeros(1,47)];
% save('P','P');
Z_BS=zeros(2,N);Z_BS(1,:)=P;Z_BS(2,:)=1-P;

b_BS=1*ones(N,1);a_BS=b_BS./(phi).*ones(N,1);a0_BS=1.0*ones(N,1);b0_BS=0.00001*ones(N,1);

pi_in=Z_BS;

converged=0;
iter=1;
a_tilde=pi_in(1,:)'.*a_BS+pi_in(2,:)'.*a0_BS;
b_tilde=pi_in(1,:)'.*b_BS+pi_in(2,:)'.*b0_BS; 
while ~converged
LAMBDA=a_tilde./b_tilde;

Sigma1=(diag(LAMBDA)+ALOS1'*ALOS1/sigmae^2)^-1;
Mu1=Sigma1*ALOS1'*y1/sigmae^2;

Sigma2=(diag(LAMBDA)+ALOS2'*ALOS2/sigmae^2)^-1;
Mu2=Sigma2*ALOS2'*y2/sigmae^2;

Sigma3=(diag(LAMBDA)+ALOS3'*ALOS3/sigmae^2)^-1;
Mu3=Sigma3*ALOS3'*y3/sigmae^2;

Sigma4=(diag(LAMBDA)+ALOS4'*ALOS4/sigmae^2)^-1;
Mu4=Sigma4*ALOS4'*y4/sigmae^2;

a_tilde=Z_BS(1,:)'.*a_BS+Z_BS(2,:)'.*a0_BS+1;
b_tilde=(abs(Mu1).^2+diag(Sigma1)+abs(Mu2).^2+diag(Sigma2)+abs(Mu3).^2+diag(Sigma3)+abs(Mu4).^2+diag(Sigma4))/4+Z_BS(1,:)'.*b_BS+Z_BS(2,:)'.*b0_BS;


S1_BS=b_BS.^a_BS./gamma(a_BS).*exp((a_BS-1).*(psi(a_tilde)...
      -log(b_tilde))-b_BS.*a_tilde./b_tilde);
S2_BS=b0_BS.^a0_BS./gamma(a0_BS).*exp((a0_BS-1).*(psi(a_tilde)...
      -log(b_tilde))-b0_BS.*a_tilde./b_tilde);


S1=pi_in(1,:)'.*S1_BS;
S2=pi_in(2,:)'.*S2_BS;
Z_BS(1,:)=S1./(S1+S2);Z_BS(2,:)=1-Z_BS(1,:);

    if iter >=50
        converged = true;
    end
    iter = iter + 1;    
end

 NMSE_TurboVBI_CommonSupport_rho(SNR,times)=norm([Mu1;Mu2;Mu3;Mu4]-x)^2/norm(x)^2;
 display(['Turbo VBI CommonSupport_Rho: ',num2str(NMSE_TurboVBI_CommonSupport_rho(SNR,times))]);
%  display('pause');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%P=K/N*ones(N,1);
P=alpha.';%[zeros(1,46) alpha zeros(1,47)];
% save('P','P');
Z_BS=zeros(2,N);Z_BS(1,:)=K/N*ones(N,1);Z_BS(2,:)=1-K/N*ones(N,1);

b_BS=1*ones(N,1);a_BS=b_BS./(phi).*ones(N,1);a0_BS=1.0*ones(N,1);b0_BS=0.00001*ones(N,1);

pi_in=Z_BS;

converged=0;
iter=1;
a_tilde=pi_in(1,:)'.*a_BS+pi_in(2,:)'.*a0_BS;
b_tilde=pi_in(1,:)'.*b_BS+pi_in(2,:)'.*b0_BS; 
pi_in(1,:)=P;pi_in(2,:)=1-P;
while ~converged
LAMBDA=a_tilde./b_tilde;

Sigma1=(diag(LAMBDA)+ALOS1'*ALOS1/sigmae^2)^-1;
Mu1=Sigma1*ALOS1'*y1/sigmae^2;

Sigma2=(diag(LAMBDA)+ALOS2'*ALOS2/sigmae^2)^-1;
Mu2=Sigma2*ALOS2'*y2/sigmae^2;

Sigma3=(diag(LAMBDA)+ALOS3'*ALOS3/sigmae^2)^-1;
Mu3=Sigma3*ALOS3'*y3/sigmae^2;

Sigma4=(diag(LAMBDA)+ALOS4'*ALOS4/sigmae^2)^-1;
Mu4=Sigma4*ALOS4'*y4/sigmae^2;

a_tilde=Z_BS(1,:)'.*a_BS+Z_BS(2,:)'.*a0_BS+1;
b_tilde=(abs(Mu1).^2+diag(Sigma1)+abs(Mu2).^2+diag(Sigma2)+abs(Mu3).^2+diag(Sigma3)+abs(Mu4).^2+diag(Sigma4))/4+Z_BS(1,:)'.*b_BS+Z_BS(2,:)'.*b0_BS;


S1_BS=b_BS.^a_BS./gamma(a_BS).*exp((a_BS-1).*(psi(a_tilde)...
      -log(b_tilde))-b_BS.*a_tilde./b_tilde);
S2_BS=b0_BS.^a0_BS./gamma(a0_BS).*exp((a0_BS-1).*(psi(a_tilde)...
      -log(b_tilde))-b0_BS.*a_tilde./b_tilde);


S1=pi_in(1,:)'.*S1_BS;
S2=pi_in(2,:)'.*S2_BS;
Z_BS(1,:)=S1./(S1+S2);Z_BS(2,:)=1-Z_BS(1,:);

    if iter >=50
        converged = true;
    end
    iter = iter + 1;    
end

 NMSE_TurboVBI_CommonSupport_rho_Gau(SNR,times)=norm([Mu1;Mu2;Mu3;Mu4]-x)^2/norm(x)^2;
 display(['Turbo VBI CommonSupport_Rho¡ª¡ªGau: ',num2str(NMSE_TurboVBI_CommonSupport_rho_Gau(SNR,times))]);
%  display('pause');

end
end
save('localization_result_L1min','NMSE_L1');
save('localizationTurboVBI_CommonSupport_rho_Gau','NMSE_TurboVBI_CommonSupport_rho_Gau');
save('localizationNMSE_TurboVBI_CommonSupport_rho','NMSE_TurboVBI_CommonSupport_rho');
save('localizationNMSE_TurboVBI_CommonSupportH1','NMSE_TurboVBI_CommonSupportH1');
save('localizationNMSE_TurboVBI_CommonSupportH1_Gau','NMSE_TurboVBI_CommonSupportH1_Gau');