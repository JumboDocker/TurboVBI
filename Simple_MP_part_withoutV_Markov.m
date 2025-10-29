function [gamma_r_out,gamma_d_out] = Simple_MP_part_withoutV_Markov(M_bar,b,c,rho10,rho01)
%仿照LiuAn老师的factorgraph，并且有Markov结构

%初始化各概率参数

fix_gamma_s = 0.11;
fix_gamma_d = 0.1;
fix_gamma_r = 0.1;


gamma_s =rho01/(rho01+rho10);
gamma_r_in = b;
gamma_d_in = c;

%初始化
gamma_fsr2s = 0.0001*ones(M_bar,1);
gamma_fsd2s = 0.0001*ones(M_bar,1);
gamma_s2fsr = 0.0001*ones(M_bar,1);
gamma_s2fsd = 0.0001*ones(M_bar,1);
gamma_fsd2d = 0.0001*ones(M_bar,1);
gamma_fsr2r = 0.0001*ones(M_bar,1);
gamma_r_out = 0.0001*ones(M_bar,1);
gamma_d_out = 0.0001*ones(M_bar,1);
pi_in = 0.0001*ones(M_bar,1);
for m=1:M_bar   
 %计算fsd->s的消息
 gamma_fsd2s(m) = 1/(1+(1-gamma_d_in(m))/(1+2*gamma_d_in(m)*fix_gamma_d/fix_gamma_s-gamma_d_in(m)-fix_gamma_d/fix_gamma_s));
 %计算fsr->s的消息   
 gamma_fsr2s(m) = 1/(1+(1-gamma_r_in(m))/(1+2*gamma_r_in(m)*fix_gamma_r/fix_gamma_s-gamma_r_in(m)-fix_gamma_r/fix_gamma_s));
 pi_in(m) = gamma_fsd2s(m)*gamma_fsr2s(m)/(gamma_fsd2s(m)*gamma_fsr2s(m)+(1-gamma_fsd2s(m))*(1-gamma_fsr2s(m)));
end
gamma_h2s_fore = 0.0001*ones(M_bar,1);
gamma_h2s_fore(1) = gamma_s;

for m=2:M_bar   
    gamma_h2s_fore(m) = (rho01*(1-pi_in(m-1))*(1-gamma_h2s_fore(m-1))+(1-rho10)*pi_in(m-1)*gamma_h2s_fore(m-1))/((1-pi_in(m-1))*(1-gamma_h2s_fore(m-1))+pi_in(m-1)*gamma_h2s_fore(m-1));    
end
gamma_h2s_back = 0.0001*ones(M_bar,1);
gamma_h2s_back(M_bar) = 1/2;
for m=M_bar-1:-1:1
    gamma_h2s_back(m) = (rho10*(pi_in(m+1)^(-1)-1)*(gamma_h2s_back(m+1)^(-1)-1)+(1-rho10))/(((1-rho01)+rho10)*(pi_in(m+1)^(-1)-1)*(gamma_h2s_back(m+1)^(-1)-1)+(1-rho10)+rho01);
end
for m=1:M_bar
%计算s->fsr的消息 
 gamma_s2fsr(m) = gamma_h2s_fore(m)*gamma_h2s_back(m)*gamma_fsd2s(m)/(gamma_h2s_fore(m)*gamma_h2s_back(m)*gamma_fsd2s(m)+(1-gamma_h2s_fore(m))*(1-gamma_h2s_back(m))*(1-gamma_fsd2s(m)));
 %计算s->fsd的消息 
 gamma_s2fsd(m) = gamma_h2s_fore(m)*gamma_h2s_back(m)*gamma_fsr2s(m)/(gamma_h2s_fore(m)*gamma_h2s_back(m)*gamma_fsr2s(m)+(1-gamma_h2s_fore(m))*(1-gamma_h2s_back(m))*(1-gamma_fsr2s(m)));
 %计算fsd->d的消息
 gamma_fsd2d(m) = gamma_s2fsd(m)*fix_gamma_d/fix_gamma_s;
 %计算fsr->r的消息
 gamma_fsr2r(m) = gamma_s2fsr(m)*fix_gamma_r/fix_gamma_s;
 
 gamma_r_out(m) = gamma_fsr2r(m);
 gamma_d_out(m) = gamma_fsd2d(m);
end

end






