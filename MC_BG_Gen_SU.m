function [x SR]=MC_BG_Gen_SU(N,K,phi,theta,rouR10,rouR01)

lambdaR=K/N;


% generate SR
transition_probabilities = [(1-rouR10) rouR10;rouR01 (1-rouR01)]; starting_value = 2; chain_length = N;
while(1)
    SR = zeros(1,chain_length);
    SR(1)=starting_value;
    for i=2:chain_length
        this_step_distribution = transition_probabilities(SR(i-1),:);
        cumulative_distribution = cumsum(this_step_distribution);
        r = rand();
        SR(i) = find(cumulative_distribution>r,1);
    end
   SR( find(SR==2))=0;
  if abs(mean(SR)-lambdaR)/lambdaR<0.005
      break;
  end
end

x=zeros(N,1);

    for n=1:N

        x(n)=SR(n)*(sqrt(phi) * (randn + 1i*randn)/sqrt(2) + theta);
    end

end