clc;
clear all;
clear;
% 
K=8;N1=250;
% M=40;
phi=1; theta=0;
N=250;
lambda=K/N;
maxiter=30;
% SNR=15;
%
% load FFT_matrix.mat; 
% load A_matrix3.mat
% load Pilot.mat
NMSE_AMP=zeros(180,15,100);
NMSE_Turbo_AMP=zeros(180,15,100);
NMSE_VBI=zeros(180,15,100);
NMSE_L1=zeros(180,15,100);
% Turbo_Est =zeros(50,15,10);
Turbo_VBI1=zeros(180,15,100);
Turbo_VBI2=zeros(180,15,100);
Turbo_VBI4=zeros(180,15,100);
Turbo_VBI_NoMar1=zeros(180,15,100);
for M=60 
for SNR=15
for times=1:3
gamma=0.1;
rouR01=gamma*lambda; % P(S_n+1=1|S_n=0)
rouR10=(1-lambda)*rouR01/lambda;
% [SR1]=[zeros(1,38) 1 1 1 zeros(1,59)];
%[SR1]=MC_BG_Gen_SU(N,K,rouR10,rouR01);
%[x]=MC_BG_Gen_SU1(N,K,phi,theta,SR1,1);

[x SR1]=MC_BG_Gen_SU(N,K,phi,theta,rouR10,rouR01);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% perm1 = randperm(M);
% F = dftmtx(M)/sqrt(M);
% F_per = F(perm1, :);
% perm2 = randperm(M);
% F_per2 = F_per(:,perm2);

% [U d V]=svd(FFT_matrix);
% A=[eye(M) zeros(M,N-M)]*diag(diag(d)+0.1)^-1*U'*FFT_matrix;
% % A=F_per2*A;
%Pilot = senMat_Gen( M,200, 'suijiPhase' );
%A=Pilot*FFT_matrix;
%A=senMat_Gen( M,250, 'suijiPhase' );
%[M temp]=size(A);  

A=rand(M,N);

 for n=1:M
     A(n,:)=A(n,:)/norm(A(n,:));
 end
u=A*x;
sigmae = sqrt(norm(u(:))^2/M*10^(-SNR/10));% variance of noise
 noise=sigmae*(randn(size(u))+1i*randn(size(u)))/sqrt(2);
% save('noise3','noise');
y= u + noise;

% %%%%%%%%%%%% Normal VBI
[NMSE_VBI(M,SNR,times)]=Normal_VBI(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
display(['Conventional VBI: ',num2str(NMSE_VBI(M,SNR,times))]);
% 
% [ x3 ] = cvxminimise( A, y , sigmae);
% NMSE_L1(M,SNR,times)= (norm(abs(x - x3),'fro')/norm(abs(x),'fro'))^2;
% display(['L1min: ',num2str(NMSE_L1(M,SNR,times))]);

% % initialize
%%%%%Liu An modify
P=ones(N,1)*0.5;%  %stands for the possobility of non-zeros.

% 1/sigma~gamma(a,b);1/sigma0~gamma(a0,b0)
b=1*ones(N,1);a=b./(phi).*ones(N,1);
a0=1*ones(N,1);
b0=0.001*ones(N,1);
Z=zeros(2,N);
Z(1,:)=P;Z(2,:)=1-P;
a0_tilde=a0;
b0_tilde=b0;
a_tilde=a;
b_tilde=b;
outiter=1;
%%%%%Liu An modify
pi_in=Z;
for outiter=1:15

converged=0;
iter=1;
%pi_in=Z;
a=a_tilde;
a0=a0_tilde;
b=b_tilde;
b0=b0_tilde;
Mu_old=0;
while ~converged
%     if iter==1;
%     Mu_old =0;
%     else
%     Mu_old=Mu;   
%     end
   
    Sigma=(diag( a0_tilde./b0_tilde.*Z(2,:)'+(a_tilde./b_tilde).*Z(1,:)')+A'*A/sigmae^2)^-1;
    %Sigma=(diag( b0_tilde./a0_tilde.*Z(2,:)'+(b_tilde./a_tilde).*Z(1,:)')^-1+A'*A/sigmae^2)^-1;
    Mu=Sigma*A'*y/sigmae^2;
   
    
    a_tilde=Z(1,:)'+a;
    b_tilde=Z(1,:)'.*(abs(Mu).^2+diag(Sigma))+b;
    a0_tilde=Z(2,:)'+a0;
    b0_tilde=Z(2,:)'.*(abs(Mu).^2+diag(Sigma))+b0;
    %b0_tilde=min(b0_tilde,1);
    
    %%%%%Liu An modify
     S1=exp(psi(a_tilde)).*pi_in(1,:)'./b_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a_tilde./b_tilde);
    S2=exp(psi(a0_tilde)).*pi_in(2,:)'./b0_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a0_tilde./b0_tilde);
    Z(1,:)=S1./(S1+S2);
    Z(2,:)=1-Z(1,:);
    
   % NMSE_ave_TurboVBI(outiter,iter)= (norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))^2;
   % NMSE_ave_TurboVBI(outiter,iter)
    if iter >=30
        converged = true;
    end
    iter = iter + 1;
   
    
end

 %NMSE_ave_TurboVBI(outiter,iter-1)
 %%%%%Liu An modify
%     S1=exp(psi(a_tilde)).*pi_in(1,:)'./b_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a_tilde./b_tilde);
%     S2=exp(psi(a0_tilde)).*pi_in(2,:)'./b0_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a0_tilde./b0_tilde);
%     Z(1,:)=S1./(S1+S2);
%     Z(2,:)=1-Z(1,:);
     

% maxsupplen=length(find(Z(1,:)>0.5));
% [~,indexsort]=sort(Z(1,:),'descend');
% support=indexsort(1:maxsupplen);
% optML=10^10;
% for ki=maxsupplen:-1:1
%     Asupp=A(:,support(1:ki));
%     if rank(Asupp'*Asupp)==ki
%         xtem= (Asupp'*Asupp)^-1*Asupp'*y;
%     else
%         xtem=zeros(ki,1);
%     end
%     if norm(y-Asupp*xtem)^2<optML
%         optML=norm(y-Asupp*xtem)^2;
%         xML=xtem;
%         suppML=support(1:ki);
%     end
% end
%     
%     xMLfinal=zeros(N,1);
%     if maxsupplen>0 
%     xMLfinal(suppML)=xML;
%     end;
%     Turbo_VBI2(M,SNR,times)=(norm(abs(x - xMLfinal),'fro')/norm(abs(x),'fro'))^2; 
%     Turbo_VBI2(M,SNR,times)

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
%  %   PI_OUT=pi_in(2,:).*Z(1,:)./(pi_in(1,:)+(1-2*pi_in(1,:)).*Z(1,:));
%     PI_OUT=Z(1,:);
     [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation
    %%%%%Liu An modify
     pi_in(1,:)=PI_IN;pi_in(2,:)=1-PI_IN;
     %Z(1,:)=PI_IN;Z(2,:)=1-PI_IN;
   
     indx=find(SR1==1);
   
    
    P_post=PI_IN.*PI_OUT./((1-PI_IN).*(1-PI_OUT)+PI_IN.*PI_OUT);

%     Z(1,indx)
%     P_post(indx).'
   
index=find(P_post>0.5);
% A1=A(:,index);
% indxlen=length(index);
% if indxlen>0 & (rank(A1'*A1)==indxlen)
% x1=(A1'*A1)^-1*A1'*y;
% else
%     x1=zeros(N,1);
% end;
% 
% if indxlen>0 & (rank(A1'*A1)==indxlen)
% x_out=zeros(N,1);
% x_out(index)=x1;
% else
% x_out=zeros(N,1);
% end;
% Turbo_VBI1(M,SNR,times)=(norm(abs(x - x_out),'fro')/norm(abs(x),'fro'))^2;
% Turbo_VBI1(M,SNR,times)

      %Z(1,:)=PI_OUT;Z(2,:)=1-PI_OUT;
%     if outiter >=50
%         converged1 = true;
% %     elseif (norm(abs(PI_IN_old-PI_IN),'fro'))<0.99
% %         converged1 = true;
%     end
%     outiter = outiter + 1;
%     f(outiter)=(norm(abs(PI_IN_old-PI_IN),'fro'))
%     NMSE_ave_all_TurboVBI(outiter)= (norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))^2
% NMSE_turbo(outiter)=NMSE_ave_TurboVBI(end);
end
 NMSE_TurboVBI(M,SNR,times)=norm(Mu-x)^2/norm(x)^2;
 display(['Turbo VBI: ',num2str(NMSE_TurboVBI(M,SNR,times))]);
 
 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
P=ones(N,1)*0.5;%K/N;  %stands for the possobility of non-zeros.

% 1/sigma~gamma(a,b);1/sigma0~gamma(a0,b0)
b=1*ones(N,1);a=b./(phi).*ones(N,1);
a0=1*ones(N,1);
b0=0.001*ones(N,1);
Z=zeros(2,N);
Z(1,:)=P;Z(2,:)=1-P;
a0_tilde=a0;
b0_tilde=b0;
a_tilde=a;
b_tilde=b;
outiter=1;
for outiter=1:10

converged=0;
iter=1;
pi_in=Z;
a=a_tilde;
a0=a0_tilde;
b=b_tilde;
b0=b0_tilde;
Mu_old=0;
while ~converged
%     if iter==1;
%     Mu_old =0;
%     else
%     Mu_old=Mu;   
%     end
   
    Sigma=(diag( a0_tilde./b0_tilde.*Z(2,:)'+(a_tilde./b_tilde).*Z(1,:)')+A'*A/sigmae^2)^-1;
    %Sigma=(diag( b0_tilde./a0_tilde.*Z(2,:)'+(b_tilde./a_tilde).*Z(1,:)')^-1+A'*A/sigmae^2)^-1;
    Mu=Sigma*A'*y/sigmae^2;
   
    
    a_tilde=Z(1,:)'+a;
    b_tilde=Z(1,:)'.*(abs(Mu).^2+diag(Sigma))+b;
    a0_tilde=Z(2,:)'+a0;
    b0_tilde=Z(2,:)'.*(abs(Mu).^2+diag(Sigma))+b0;
    %b0_tilde=min(b0_tilde,1);
    
     S1=exp(psi(a_tilde)).*pi_in(1,:)'./b_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a_tilde./b_tilde);
    S2=exp(psi(a0_tilde)).*pi_in(2,:)'./b0_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a0_tilde./b0_tilde);
    Z(1,:)=S1./(S1+S2);
    Z(2,:)=1-Z(1,:);
    
    %NMSE_ave_TurboVBI(outiter,iter)= (norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))^2;
   % NMSE_ave_TurboVBI(outiter,iter)
    if iter >=30
        converged = true;
    end
    iter = iter + 1;
   
    
end

 %NMSE_ave_TurboVBI(outiter,iter-1)
%     S1=exp(psi(a_tilde)).*pi_in(1,:)'./b_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a_tilde./b_tilde);
%     S2=exp(psi(a0_tilde)).*pi_in(2,:)'./b0_tilde.*exp(-(abs(Mu).^2+(diag(Sigma))).*a0_tilde./b0_tilde);
%     Z(1,:)=S1./(S1+S2);
%     Z(2,:)=1-Z(1,:);
     

% maxsupplen=length(find(Z(1,:)>0.5));
% [~,indexsort]=sort(Z(1,:),'descend');
% support=indexsort(1:maxsupplen);
% optML=10^10;
% for ki=maxsupplen:-1:1
%     Asupp=A(:,support(1:ki));
%     if rank(Asupp'*Asupp)==ki
%         xtem= (Asupp'*Asupp)^-1*Asupp'*y;
%     else
%         xtem=zeros(ki,1);
%     end
%     if norm(y-Asupp*xtem)^2<optML
%         optML=norm(y-Asupp*xtem)^2;
%         xML=xtem;
%         suppML=support(1:ki);
%     end
% end
%     
%     xMLfinal=zeros(N,1);
%     if maxsupplen>0 
%     xMLfinal(suppML)=xML;
%     end;
%     Turbo_VBI2(M,SNR,times)=(norm(abs(x - xMLfinal),'fro')/norm(abs(x),'fro'))^2; 
%     Turbo_VBI2(M,SNR,times)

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
%  %   PI_OUT=pi_in(2,:).*Z(1,:)./(pi_in(1,:)+(1-2*pi_in(1,:)).*Z(1,:));
%     PI_OUT=Z(1,:);
     [PI_IN] = PI_OUT; %support estimation
     Z(1,:)=PI_IN;Z(2,:)=1-PI_IN;

% A1=A(:,index);
% indxlen=length(index);
% if indxlen>0 & (rank(A1'*A1)==indxlen)
% x1=(A1'*A1)^-1*A1'*y;
% else
%     x1=zeros(N,1);
% end;
% 
% if indxlen>0 & (rank(A1'*A1)==indxlen)
% x_out=zeros(N,1);
% x_out(index)=x1;
% else
% x_out=zeros(N,1);
% end;
% Turbo_VBI1(M,SNR,times)=(norm(abs(x - x_out),'fro')/norm(abs(x),'fro'))^2;
% Turbo_VBI1(M,SNR,times)

      %Z(1,:)=PI_OUT;Z(2,:)=1-PI_OUT;
%     if outiter >=50
%         converged1 = true;
% %     elseif (norm(abs(PI_IN_old-PI_IN),'fro'))<0.99
% %         converged1 = true;
%     end
%     outiter = outiter + 1;
%     f(outiter)=(norm(abs(PI_IN_old-PI_IN),'fro'))
%     NMSE_ave_all_TurboVBI(outiter)= (norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))^2
% NMSE_turbo(outiter)=NMSE_ave_TurboVBI(end);
end
 NMSE_TurboVBI_noMark(M,SNR,times)=norm(Mu-x)^2/norm(x)^2;
 display(['Turbo VBI noMark: ',num2str(NMSE_TurboVBI_noMark(M,SNR,times))]);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%% AMP algorithm
[~,NMSE_AMP(M,SNR,times)]=AMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta);


[Mu,NMSE_Turbo_AMP(M,SNR,times)]=Turbo_AMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta,rouR10,rouR01);
% [x_POST,NMSE_CS]=Modified_Turbo_CS(y,A,x,N,K,M,100,sigmae,phi,theta,rouR10,rouR01)
% [x_POST,NMSE_CS1]=Modified_Turbo_CS1(y,A,x,N,K,M,100,sigmae,phi,theta,rouR10,rouR01);
% [ NMSE ] = Turbo_CS( K,A,x,y,M,N,100,sigmae^2,true,true )
end
end
end 
% TUrbo_AMP  0.2136  0.2349  0.0559
% L1 0.2318            0.0852
% VBI 0.2070   0.0214 0.0427
% % Turbo_VBI1=  0.3421  0.0774  0.0403
% VBI2 0.3097 0.0359  0.0100
% VBI4 0.2594  0.0828
% Turbo_VBI_NoMar1 0.4380 0.0828
% % AMP_NMSE=[0.3660 0.2659 0.3002 0.3076 0.2113]  0.2243 0.2282 0.0622