clear;
K=6;N=32;M=18;
% K=10;N=100;M=20;
phi=1; theta=0;
lambda=K/N;
maxiter=20;
snr=20:8:40;
Q = size(snr,2);
Ite = 50;
cor=0.05;
rouR01=cor*lambda; % P(S_n+1=1|S_n=0)
rouR10=(1-lambda)*rouR01/lambda;



for q=1:1:Q
    
    

SNR = snr(q);
Nmse11 = 0;
Nmse12 = 0;
Nmse21 = 0;
Nmse22 = 0;
for ite = 1:Ite
load('x');
load('x2');
% % rouR01=0.05; % P(S_n+1=1|S_n=0)
% % rouR10=0.05;
% [x SR]=MC_BG_Gen_SU(N,K,phi,theta,rouR10,rouR01);
% IDX = find(abs(x)>0.1);
% suplength = size(IDX,1);
% x2 = zeros(N,1);
% x2(IDX(1:suplength-1)) = 1/sqrt(2)*(randn(suplength-1,1)+1j*randn(suplength-1,1));
% idxvec = 1:1:100;
% idxvec(IDX)=[];
% idx2 = idxvec(randperm(N-K,1));
% x2(idx2) = 1/sqrt(2)*(randn(1,1)+1j*randn(1,1));
%     
% %  A = senMat_Gen( M, N, 'CGauss' ); %partial DFT matrix
A = senMat_Gen( M, N, 'pDFT' ); %partial DFT matrix
A2 = senMat_Gen( M, N, 'pDFT' );
%A= rand(M,N);






u=A*x;
sigmae = sqrt(norm(u(:))^2/M*10^(-SNR/10));% variance of noise
y= u + sigmae*(randn(size(u))+1i*randn(size(u)))/sqrt(2);
 
u2=A2*x2;
sigmae2 = sqrt(norm(u2(:))^2/M*10^(-SNR/10));% variance of noise
y2= u2 + sigmae2*(randn(size(u2))+1i*randn(size(u2)))/sqrt(2);


% initialize
% P=ones(N,1)/1000;  %stands for the possobility of non-zeros.
x_supp=find(x);
x_supp2=find(x2);


%%%%%%%%%%%%%%%%% Turbo-VBI%%%%%%%%%%%%%%%%%%%%%%
Mu = ones(N,1);
%% rho=gamma(a,b)^s*gamma(a0,b0)^(1-s)
P=K/N*ones(N,1);
b=1*ones(N,1);a=b./(phi).*ones(N,1);
a0=1*ones(N,1);
b0=0.001*ones(N,1);
Z=zeros(2,N);
Z(1,:)=P;Z(2,:)=1-P;
pi_in = Z;
pi_in2 = Z;


for outiter=1:15
    iter=1;
    if  outiter==1
        PI_IN=pi_in(1,:)';
        PI_IN2=pi_in2(1,:)';
    end

    [NMSE_ave_TurboVBI,Mu,Z] = VBIForTest(N,A,sigmae,y,x,pi_in,PI_IN,a,a0,b,b0,iter);
    [NMSE_ave_TurboVBI2,Mu2,Z2] = VBIForTest(N,A2,sigmae2,y2,x2,pi_in2,PI_IN2,a,a0,b,b0,iter);
    Z11=Z.';
    Z22= Z2.';
    PI_OUT=zeros(N,1);
    for n=1:N
        if pi_in(1,n)==1 || Z(1,n)==1
            PI_OUT(n)=1;
        elseif  pi_in(1,n)==0 || Z(1,n)==0
             PI_OUT(n)=0;
        else
             PI_OUT(n)=pi_in(2,n).*Z(1,n)./(pi_in(1,n)+(1-2*pi_in(1,n)).*Z(1,n));
        end
    end
%     PI_OUT = Z(1,:)';
    PI_OUT2=zeros(N,1);
    for n=1:N
        if pi_in2(1,n)==1 || Z2(1,n)==1
            PI_OUT2(n)=1;
        elseif  pi_in2(1,n)==0 || Z2(1,n)==0
             PI_OUT2(n)=0;
        else
             PI_OUT2(n)=pi_in2(2,n).*Z2(1,n)./(pi_in2(1,n)+(1-2*pi_in2(1,n)).*Z2(1,n));
        end
    end
%     PI_OUT2 = Z2(1,:)';
     [PI_IN,PI_IN2] = Simple_MP_part_withoutV_Markov(N,PI_OUT,PI_OUT2,rouR01,rouR10);
%      PI_IN = 0.0001*ones(N,1);
%      PI_IN2 = 0.0001*ones(N,1);
%      PI_IN = 0.01*ones(N,1);
%      PI_IN(x_supp) = 0.99;
%      PI_IN2 = 0.01*ones(N,1);
%      PI_IN2(x_supp2) = 0.99;
%      [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation


      pi_in(1,:)= Z(1,:);
      pi_in(2,:)= 1-pi_in(1,:);
      pi_in2(1,:)= Z2(1,:);
      pi_in2(2,:)= 1-pi_in2(1,:);
%     NMSE_ave_all_TurboVBI11(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%     NMSE_ave_all_TurboVBI22(outiter)= 20*log10(norm(abs(x2 - Mu2),'fro')/norm(abs(x2),'fro'));
       NMSE_ave_all_TurboVBI11(outiter)= norm(abs(x - Mu),'fro')^2/norm(abs(x),'fro')^2;
    NMSE_ave_all_TurboVBI22(outiter)=norm(abs(x2 - Mu2),'fro')^2/norm(abs(x2),'fro')^2;
end
Nmse11 = Nmse11+ NMSE_ave_all_TurboVBI11(1);
Nmse12 = Nmse12+ NMSE_ave_all_TurboVBI11(outiter);
Nmse21 = Nmse21+ NMSE_ave_all_TurboVBI22(1);
Nmse22 = Nmse22+ NMSE_ave_all_TurboVBI22(outiter);
end

nmse11(q) = Nmse11/Ite;
nmse12(q) = Nmse12/Ite;
nmse21(q) = Nmse21/Ite;
nmse22(q) = Nmse22/Ite;
NMSE_ave_all_TurboVBI11=0;
NMSE_ave_all_TurboVBI22=0;
end

figure;
semilogy(snr,nmse11,'b',snr,nmse12,'--b',snr,nmse21,'r',snr,nmse22,'--r');
xlabel('SNR');
ylabel('nmse');
legend('NMSER','NMSERMP','NMSEC','NMSECMP');











   
