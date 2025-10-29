clear;
K=10;N=100;M=20;
phi=1; theta=0;
lambda=K/N;
maxiter=20;
snr=0:5:40;
Q = size(snr,2);
Ite = 200;
cor=0.05;
rouR01=cor*lambda; % P(S_n+1=1|S_n=0)
rouR10=(1-lambda)*rouR01/lambda;

for q=1:1:Q
    
    

SNR = snr(q);
Nmse1 = 0;
Nmse2 = 0;
for ite = 1:Ite

% rouR01=0.05; % P(S_n+1=1|S_n=0)
% rouR10=0.05;
[x SR]=MC_BG_Gen_SU(N,K,phi,theta,rouR10,rouR01);
%  A = senMat_Gen( M, N, 'CGauss' ); %partial DFT matrix
A = senMat_Gen( M, N, 'pDFT' ); %partial DFT matrix
%A= rand(M,N);




% c=3e8;f=7e9;lambda=c/f;
% px=[0,0]; %user position 
% pl=[-25,25];%BS position
% pl_tilde=zeros(M,2); % antenna coordinate relative to antenna center
% for m=1:M/2
%     pl_tilde(m,:)=[0,lambda/4+lambda/2*(m-1)];
% end
% for m=M/2+1:M
%    pl_tilde(m,:)=[0,-lambda/4-lambda/2*(m-M/2-1)];  
% end
% Q=N; %Grid number
% PI=zeros(Q,2);% Grid coordinate
% n=sqrt(Q); % side length
% for i=1:n
%  PI((i-1)*n+1:i*n,1)=[-2.5-(n/2-1)*5:5:2.5+(n/2-1)*5]; % grid size: 25m^2
%  PI((i-1)*n+1:i*n,2)=2.5+(n/2-1)*5-5*(i-1);
% end
% Theta=zeros(Q,1);%corresponding angle
% for i=1:Q
%     Theta(i)=atan((PI(i,2)-pl(2))/(PI(i,1)-pl(1)))+pi*(PI(i,1)<pl(1));
% end
% ALOS=zeros(M,Q);%measurement matrix
% for q=1:Q
%     for m=1:M
%         ALOS(m,q)=exp(2*pi*1j/lambda*pl_tilde(m,:)*[cos(Theta(q));sin(Theta(q))]);
%     end
% end
% A=ALOS;
%  for n=1:N
%      A(:,n)=A(:,n)/norm(A(:,n));
%  end

u=A*x;
sigmae = sqrt(norm(u(:))^2/M*10^(-SNR/10));% variance of noise
y= u + sigmae*(randn(size(u))+1i*randn(size(u)))/sqrt(2);
 

% initialize
% P=ones(N,1)/1000;  %stands for the possobility of non-zeros.
 x_supp=find(x);
% for ii=1:K
%     p1=rand(1)/2+0.3;
%     P(x_supp(ii),:)= [p1];
% end
% P=zeros(N,1);
% P(x_supp)=1;

%P=0.5*ones(N,1);
% P=zeros(N,1);
% P(x_supp)=0.2;
% p(x_supp-1)=0.2;
% p(x_supp+1)=0.2;
% p(x_supp-10)=0.2;
% p(x_supp+10)=0.2;

% 
%%%%%%%%%%%%%%% reweighted-L1-Laplace-Gamma prior %%%%%%%%%%%%%%%%%%%%%
% Mu=ones(N,1);
% a0=1; b0=0.001; b=1;a=b*sqrt(2/(phi));
% Q=P;
% for outiter=1:10
% pi_in=Q;
% iter=1;converged=0;
% while ~converged
% lambda=Q.*(a+1)./(b+abs(Mu))+(1-Q).*(a0+1)./(b0+abs(Mu));
%    cvx_begin quiet
%         variable x_hat(N,1) complex;
%             minimize(1/sigmae^2*quad_form(A*x_hat-y,eye(M))+sum(lambda.*abs(x_hat)));%norm(w(:,k));
%     cvx_end
%     
%     Mu=x_hat;
%     NMSE_ave(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%     if iter >=15
%         converged = true;
%     end
%     iter = iter + 1;
% % S1=Q*a*b^a./2./(b+abs(Mu)).^(a+1);
% % S0=(1-Q)*a0*b0^a0./2./(b0+abs(Mu)).^(a0+1);
% % Q=S1./(S1+S0);
% end 
% S1=Q*a*b^a./2./((b+abs(Mu)).^(a+1));
% S0=(1-Q)*a0*b0^a0./2./((b0+abs(Mu)).^(a0+1));
% Q=S1./(S1+S0);
% Q(x_supp)
% Exp_S_Weight=Q;
% PI_OUT=(1-pi_in).*Q./(pi_in+(1-2*pi_in).*Q);
%     %PI_OUT=Z(1,:);
% [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation
% Q=PI_IN;
% NMSE_ave_all_WeightL1(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))
% 
% end
% 

%%%%%%%%%%%%%%%%% Reweighted_L1_Gaussian-Gamma-weightedL1%%%%%%%%%%%%%
% 
% Mu=ones(N,1);
% a0=1; b0=0.01; b=1;a=b*(1/(phi));
% Q=P;
% lambda=1/(phi*K/N)*ones(N,1);
% for outiter=1:10
% pi_in=Q;
% iter=1;converged=0;
% while ~converged
% lambda=Q.*(a+1)./(b+abs(Mu).^2)+(1-Q).*(a0+1)./(b0+abs(Mu).^2);
% Sigma=(diag(lambda)+A'*A/sigmae^2)^-1;
% Mu=Sigma*A'*y/sigmae^2;
% 
% NMSE_ave(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%     if iter >=15
%         converged = true;
%     end
%     iter = iter + 1;
% % S1=Q*a*b^a./2./(b+abs(Mu)).^(a+1);
% % S0=(1-Q)*a0*b0^a0./2./(b0+abs(Mu)).^(a0+1);
% % Q=S1./(S1+S0);
% end 
% S1=Q*a*b^a./pi./((b+abs(Mu).^2).^(a+1));
% S0=(1-Q)*a0*b0^a0./pi./((b0+abs(Mu).^2).^(a0+1));
% Q=S1./(S1+S0);
% Q(x_supp)
% Exp_S_WeightNEW=Q;
% PI_OUT=(1-pi_in).*Q./(pi_in+(1-2*pi_in).*Q);
%     %PI_OUT=Z(1,:);
% [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation
% Q=PI_IN;
% NMSE_ave_all_WeightL1new(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))
% 
% end


%%%%%%%%%%%%%%%%% Turbo-VBI%%%%%%%%%%%%%%%%%%%%%%
Mu = ones(N,1);
%% rho=gamma(a,b)^s*gamma(a0,b0)^(1-s)
P=K/N*ones(N,1);
b=1*ones(N,1);a=b./(phi).*ones(N,1);
a0=1*ones(N,1);
b0=0.001*ones(N,1);
Z=zeros(2,N);
Z(1,:)=P;Z(2,:)=1-P;
pi_in=Z;
tem  = pi_in;


for outiter=1:15
    converged=0;
iter=1;
if  outiter==1
    PI_IN=pi_in(1,:)';
end
Z = pi_in;
a_tilde=pi_in(1,:)'.*a+pi_in(2,:)'.*a0;
b_tilde=pi_in(1,:)'.*b+pi_in(2,:)'.*b0;
% pi_in =tem;
Mu_last = ones(N,1);
20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))
while ~converged
    LAMBDA=a_tilde./b_tilde;
    Sigma=(diag(LAMBDA)+A'*A/sigmae^2)^-1;
    Mu=Sigma*A'*y/sigmae^2; 
    
    20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'))
    error = norm(Mu-Mu_last);
    Mu_last = Mu;
    
    a_tilde=Z(1,:)'.*a+Z(2,:)'.*a0+1;
    b_tilde=(abs(Mu).^2+diag(Sigma))+Z(1,:)'.*b+Z(2,:)'.*b0;


S1=PI_IN.*b.^a./gamma(a).*exp((a-1).*(psi(a_tilde)-log(b_tilde))-b.*a_tilde./b_tilde);
S2=(ones(N,1)-PI_IN).*b0.^a0./gamma(a0).*exp((a0-1).*(psi(a_tilde)-log(b_tilde))-b0.*a_tilde./b_tilde);
Z(1,:)=S1./(S1+S2);
Z(2,:)=1-Z(1,:);


    NMSE_ave_TurboVBI(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%     if iter >=30
%         converged = true;
%     end

     if (iter >=30||error<5e-3)
         converged = true;
     end
    iter = iter + 1;
    
end
  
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
% PI_OUT = Z(1,:)';

    [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation

%       pi_in(1,:)= PI_IN;
%       pi_in(2,:)= 1-pi_in(1,:);
%     pi_in(1,:)=(PI_IN.*PI_OUT)./((PI_IN.*PI_OUT)+((1-PI_IN).*(1-PI_OUT)));
%     pi_in(2,:)= 1-pi_in(1,:);
%     pi_in(1,find(pi_in(1,:)<0.1))=0.1;
%     pi_in(2,:)= 1-pi_in(1,:);
      pi_in(1,:)= Z(1,:);
      pi_in(2,:)= 1-pi_in(1,:);
    NMSE_ave_all_TurboVBI1(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));

end
Nmse1 = Nmse1+ NMSE_ave_all_TurboVBI1(1);
Nmse2 = Nmse2+ NMSE_ave_all_TurboVBI1(outiter);

end

nmse1(q) = Nmse1/Ite;
nmse2(q) = Nmse2/Ite;
NMSE_ave_all_TurboVBI1=0;

end

figure;
plot(snr,nmse1,'b',snr,nmse2,'r');
xlabel('SNR');
ylabel('nmse');
legend('NMSER','NMSERMP');

% NMSE_turbo=NMSE_ave_all_TurboVBI1(end);
% fprintf('========TurboVBI-1==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE_turbo,1));


% % %% rho=gamma(a,b)^s*gamma(a0,b0)^(1-s), change update order & (Mu,Sigma)initialization
% P=K/N*ones(N,1);
% b=1*ones(N,1);a=b./(phi).*ones(N,1);
% a0=1*ones(N,1);
% b0=0.001*ones(N,1);
% Z=zeros(2,N);
% Z(1,:)=P;Z(2,:)=1-P;
% pi_in=Z;
% a_tilde=pi_in(1,:)'.*a+pi_in(2,:)'.*a0;
% b_tilde=pi_in(1,:)'.*b+pi_in(2,:)'.*b0;
% 
% %%%%%%%%% initialization %%%%%%%%%%
% Initial=2;
% switch Initial
%     case 1 % simple initialization
%         LAMBDA=a_tilde./b_tilde;
%         Sigma=(diag(LAMBDA)+A'*A/sigmae^2)^-1;
%         Mu=Sigma*A'*y/sigmae^2;
%     case 2 % complex initialization
%         iter=1;
%         converged=0;
%         while ~converged
%             LAMBDA=a_tilde./b_tilde;
%             Sigma=(diag(LAMBDA)+A'*A/sigmae^2)^-1;
%             Mu=Sigma*A'*y/sigmae^2;
%             
%             a_tilde=Z(1,:)'.*a+Z(2,:)'.*a0+1;
%             b_tilde=(abs(Mu).^2+diag(Sigma))+Z(1,:)'.*b+Z(2,:)'.*b0;
%             
%             S1=pi_in(1,:)'.*b.^a./gamma(a).*exp((a-1).*(psi(a_tilde)-log(b_tilde))-b.*a_tilde./b_tilde);
%             S2=pi_in(2,:)'.*b0.^a0./gamma(a0).*exp((a0-1).*(psi(a_tilde)-log(b_tilde))-b0.*a_tilde./b_tilde);
%             Z(1,:)=S1./(S1+S2);
%             Z(2,:)=1-Z(1,:);
%             
%             
%             NMSE_ave_TurboVBI(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%             if iter >=30
%                 converged = true;
%             end
%             iter = iter + 1;
%         end
%         
% %         LAMBDA=a_tilde./b_tilde;
% %         Sigma=(diag(LAMBDA)+A'*A/sigmae^2)^-1;
% %         Mu=Sigma*A'*y/sigmae^2;
% %         a_tilde=Z(1,:)'.*a+Z(2,:)'.*a0+1;
% %         b_tilde=(abs(Mu).^2+diag(Sigma))+Z(1,:)'.*b+Z(2,:)'.*b0;
%         
%         PI_OUT=zeros(N,1);
%         for n=1:N
%             if pi_in(1,n)==1 || Z(1,n)==1
%                 PI_OUT(n)=1;
%             elseif  pi_in(1,n)==0 || Z(1,n)==0
%                 PI_OUT(n)=0;
%             else
%                 PI_OUT(n)=pi_in(2,n).*Z(1,n)./(pi_in(1,n)+(1-2*pi_in(1,n)).*Z(1,n));
%             end
%         end
%         [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation
%         pi_in(1,:)=PI_IN;pi_in(2,:)=1-PI_IN;
%         
%         
% end
% 
% % 
% % 
% % 
% % 
% % 
% for outiter=1:15
% converged=0;
% iter=1;
% % pi_in=Z;
% a_tilde=pi_in(1,:)'.*a+pi_in(2,:)'.*a0;
% b_tilde=pi_in(1,:)'.*b+pi_in(2,:)'.*b0;
% 
% while ~converged
%     
%     S1=pi_in(1,:)'.*b.^a./gamma(a).*exp((a-1).*(psi(a_tilde)-log(b_tilde))-b.*a_tilde./b_tilde);
%     S2=pi_in(2,:)'.*b0.^a0./gamma(a0).*exp((a0-1).*(psi(a_tilde)-log(b_tilde))-b0.*a_tilde./b_tilde);
%     Z(1,:)=S1./(S1+S2);
%     Z(2,:)=1-Z(1,:);
%     
%     
%      a_tilde=Z(1,:)'.*a+Z(2,:)'.*a0+1;
%      b_tilde=(abs(Mu).^2+diag(Sigma))+Z(1,:)'.*b+Z(2,:)'.*b0;
% %     
%     LAMBDA=a_tilde./b_tilde;
%     Sigma=(diag(LAMBDA)+A'*A/sigmae^2)^-1;
%     Mu=Sigma*A'*y/sigmae^2;
%    
%      
%     NMSE_ave_TurboVBI(iter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
%     if iter >=30
%         converged = true;
%     end
%     iter = iter + 1;
%     
% end
% 
%     
%  Exp_S_VBI2=Z(1,:);
%  Z(1,x_supp);
%     PI_OUT=zeros(N,1);
%     for n=1:N
%         if pi_in(1,n)==1 || Z(1,n)==1
%             PI_OUT(n)=1;
%         elseif  pi_in(1,n)==0 || Z(1,n)==0
%              PI_OUT(n)=0;
%         else
%              PI_OUT(n)=pi_in(2,n).*Z(1,n)./(pi_in(1,n)+(1-2*pi_in(1,n)).*Z(1,n));
%         end
%     end
%  %   PI_OUT=pi_in(2,:).*Z(1,:)./(pi_in(1,:)+(1-2*pi_in(1,:)).*Z(1,:));
%     %PI_OUT=Z(1,:);
%     [PI_IN] = SPD_MC( PI_OUT, rouR01,rouR10 ); %support estimation
%  %   Z(1,:)=PI_IN;Z(2,:)=1-PI_IN;
%     pi_in(1,:)=PI_IN;pi_in(2,:)=1-PI_IN;
%     NMSE_ave_all_TurboVBI2(outiter)= 20*log10(norm(abs(x - Mu),'fro')/norm(abs(x),'fro'));
% 
% end
% NMSE_turbo=NMSE_ave_all_TurboVBI2(end);
% fprintf('========TurboVBI2==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE_turbo,1));







figure
% plot(Exp_S_Weight,'r');
% hold on;
% plot(Exp_S_WeightNEW,'y');
% hold on;
plot(Exp_S_VBI,'b');
hold on;
plot(Exp_S_VBI1,'m');
hold on;
 plot(Exp_S_VBI2,'k');
 hold on;
plot(SR/2,'g');

% %%%%%%%%%%%% Normal weighted L1
% [NMSE_WeightL1]=Weighted_L1(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
% fprintf('========Weighted_L1==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE_WeightL1,1));
%%%%%%%%%%%%% Normal VBI
[NMSE_VBI]=Normal_VBI(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
fprintf('========VBI==========\n');
fprintf('NMSE = %fdB\n',mean(NMSE_VBI,1));
% %%%%%%%%%%%% LASSO
% [NMSE4,S]=LASSO_my(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
% fprintf('========LASSO==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE4,1));
% %%%%%%%%%%%%%% AMP algorithm
% [~,NMSE2]=AMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta);
% fprintf('========AMP==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE2,1));
% [x_POST,NMSE_TOAMP]=Turbo_OAMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta,rouR10,rouR01);
% fprintf('========Turbo_OAMP==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE_TOAMP,1));
% 
% [Mu,NMSE3]=Turbo_AMP(y,A,x,N,K,M,maxiter,sigmae,phi,theta,rouR10,rouR01);
% fprintf('========Turbo-AMP==========\n');
% fprintf('NMSE = %fdB\n',mean(NMSE3,1));
   
