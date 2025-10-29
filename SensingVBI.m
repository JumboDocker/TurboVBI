function [NMSER,Mu_xr,d_hat,mur_hat,ite] = SensingVBI(Vec_y_rn,F_theta,X_r,M,T1,M_bar,MAX_ite,a1,b1,a1_bar,b1_bar,ar0,br0,d_hat,d_tem)
%无先验初始化support矩阵：alpha,beta,d

       

a_xr=a1*ones(M_bar,1);
b_xr=b1*ones(M_bar,1);
a_xr_bar=a1_bar*ones(M_bar,1);
b_xr_bar=b1_bar*ones(M_bar,1);
a_xr_tilde = d_hat.*a_xr+(ones(M_bar,1)-d_hat).*a_xr_bar;
b_xr_tilde = d_hat.*b_xr+(ones(M_bar,1)-d_hat).*b_xr_bar;   
eta_hat=a_xr_tilde./b_xr_tilde;

%初始化sparse matrix:X_r
Sigma_xr=(diag(eta_hat)+(F_theta')*F_theta)^-1;
Mu_xr=Sigma_xr*(F_theta)'*Vec_y_rn;
Mu_xr_tem11=Mu_xr;


epsilon=1e-5;
error=1;
ite=1;

while error>epsilon && ite<30
    if ite>=MAX_ite
      break
    end

 
 
 %更新X_r%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
 %更新noiser：mur%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    sum_t1=(Vec_y_rn-F_theta*Mu_xr)'*(Vec_y_rn-F_theta*Mu_xr)+trace(F_theta'*F_theta*Sigma_xr);
    ar0_tidle=ar0+M*T1;
    br0_tidle=br0+sum_t1;
    mur_hat=ar0_tidle/br0_tidle; 
 
 %更新X_r的每一列的期望和方差
Sigma_xr=pinv(diag(eta_hat)+mur_hat*(F_theta')*F_theta);
tem=(F_theta)'*Vec_y_rn;
Mu_xr=mur_hat*Sigma_xr*(F_theta)'*Vec_y_rn;
error=norm(Mu_xr-Mu_xr_tem11,2)^2/M_bar;
Mu_xr_tem11=Mu_xr;
%norm(Mu_xr,2)^2/
 
%更新precision：eta
Mu_xr_norm = zeros(M_bar,1);
for i=1:1:M_bar
    Mu_xr_norm(i) = norm(Mu_xr(i))^2+Sigma_xr(i,i);
end
a_xr_tilde = d_hat.*a_xr+(ones(M_bar,1)-d_hat).*a_xr_bar+ones(M_bar,1);
b_xr_tilde = d_hat.*b_xr+(ones(M_bar,1)-d_hat).*b_xr_bar+Mu_xr_norm;   
eta_hat=a_xr_tilde./b_xr_tilde;

 
 %更新support：d
 d_hat=zeros(M_bar,1);
 for i=1:1:M_bar
     denom1=b_xr(i)^a_xr(i)*(1/gamma(a_xr(i)))*exp((a_xr(i)-1)*(psi(a_xr_tilde(i))-log(b_xr_tilde(i))))*exp(-b_xr(i)*eta_hat(i));
     denom2=b_xr_bar(i)^a_xr_bar(i)*(1/gamma(a_xr_bar(i)))*exp((a_xr_bar(i)-1)*(psi(a_xr_tilde(i))-log(b_xr_tilde(i))))*exp(-b_xr_bar(i)*eta_hat(i));
     C=d_tem(i)*denom1+(1-d_tem(i))*denom2;
     d_hat(i)= d_tem(i)*denom1/C; 
 end


   nmser=norm(Mu_xr-X_r,'fro')^2/norm(X_r,'fro')^2;
   NMSER(ite)=nmser
   
  
   ite=ite+1;
   


end
end

