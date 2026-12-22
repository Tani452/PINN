import torch   
#Imports the main pytorch library
import time
import torch.nn as nn  
#torch.nn containes tools for creating neural networks
import matplotlib.pyplot as plt
class PINN(nn.Module):  
#A class PINN is collected implying inheritance from nn.Module  which is PyTorch's basic parent class for neural netowrks  
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(       #nn.Sequential means send the inputs through these layers one after another
            nn.Linear(1, 20),
            nn.Tanh(),
            nn.Linear(20, 20),
            nn.Tanh(),
            nn.Linear(20, 20),
            nn.Tanh(),
            nn.Linear(20, 1)
        )
    def forward(self, t):           #The forward function tells python what should happen when data enters your model
        return self.network(t)
e2_errors=[]
einf_errors=[]
l2_errors=[]
linf_errors=[]
training_times=[]
final_losses=[]
seeds=[0,1,2,3,4,5,6,7,8,9]
for seed in seeds:
    print("\nRunning with seed",seed)
    print("--------------------------")
    torch.manual_seed(seed)  #gives each seed the same initial weights 
    model = PINN()
    t = torch.linspace(0, 5, 1000).reshape(-1, 1)  #Creates 100 equally spaced numbers between 0 and 5
    t.requires_grad_(True)      #Enabling differentiation wrt t

    #Optimizer changes the neural networks weights and biases in order to reduce the loss 

    optimizer = torch.optim.Adam(
        model.parameters(),  #Gives Adam an access to all the trainable weights and biases inside my neural network
        lr=0.001                #Learning rate parameter
    )
    start_time=time.perf_counter()
    epochs = 5000
    for epoch in range(epochs):
        optimizer.zero_grad()       #To clear out the prvious iteration gradients
        y = model(t)                #final output after passing t through several layers of neural network

        #The below line calculates the derivative 

        dy_dt = torch.autograd.grad(
            y,
            t,
            grad_outputs=torch.ones_like(y),     #some extra information needed 
            create_graph=True               #Tells PyTorch to keep the derivative calculation as part of the computational
                                            #graph as it might be needed later for calculations 
        )[0]                                

        #autograd returns its result as tuple ...something like (dy_dt,) so to get the actual derivative tensor [0] is used

        residual = dy_dt + y
        ode_loss = torch.mean(residual ** 2)
        t0 = torch.tensor([[0.0]])                #We set an initial 1condition of t0=0
        y0_prediction = model(t0)           #asks the model what do you predict when t0=0
        ic_loss = (y0_prediction - 1) ** 2        
        loss = ode_loss + ic_loss.mean()
        loss.backward()         #gives way to back propagation learning
        optimizer.step()        #Adam uses the gradients calculated by the above line and updates the parameters
    end_time=time.perf_counter()
    final_losses.append(loss.item())#loss is a tensor so in order to convert it inot scalar we use .item()
    print("Final loss =",loss.item())
    t_test = torch.linspace(0, 5, 200).reshape(-1, 1)       #creating testing points
    with torch.no_grad():           #no derivative needed now thus no_grad
        y_pred = model(t_test)

    #Exact Solution
    y_exact = torch.exp(-t_test)


    #L2 error
    l2_error=torch.sqrt(
        torch.sum((y_pred-y_exact)**2)/
        torch.sum(y_exact**2)
    )

    #L_infinity error
    linf_error=torch.max(torch.abs(y_pred-y_exact))

    #E2 error
    e2_error = torch.sqrt(torch.mean((y_pred - y_exact)**2))

    #E infinity error
    einf_error = torch.max(torch.abs(y_pred - y_exact))

    training_time=end_time-start_time
    l2_errors.append(l2_error.item())
    linf_errors.append(linf_error.item())
    e2_errors.append(e2_error.item())      
    einf_errors.append(einf_error.item())
    training_times.append(training_time)
    print("L2 Error: ",l2_error.item())
    print("L infinity Error: ",linf_error.item())
    print("e2 Error: ", e2_error.item())    
    print("e infinity Error: ", einf_error.item()) 
    print("Training time =",training_time)

print("\n================================")
print("Results for all 10 seeds")
print("==================================")
for i in range(10):
    print(
        f"Seed {seeds[i]}: "
        f"L2 = {l2_errors[i]:.7f}, "
        f"Linf = {linf_errors[i]:.7f}, "
        f"e2 = {e2_errors[i]:.7f}, "          
        f"einf = {einf_errors[i]:.7f}, "      
        f"Time = {training_times[i]:.3f}s"
    )
loss_tensor=torch.tensor(final_losses)
l2_tensor=torch.tensor(l2_errors)
linf_tensor=torch.tensor(linf_errors)
e2_tensor=torch.tensor(e2_errors)         
einf_tensor=torch.tensor(einf_errors)     
time_tensor=torch.tensor(training_times)
print("\nAverage results")

mean_loss = torch.mean(loss_tensor)
mean_l2 = torch.mean(l2_tensor)
mean_linf = torch.mean(linf_tensor)
mean_e2 = torch.mean(e2_tensor)           
mean_einf = torch.mean(einf_tensor)
mean_time = torch.mean(time_tensor)

sd_loss = torch.std(loss_tensor)
sd_l2=torch.std(l2_tensor)
sd_linf=torch.std(linf_tensor)
sd_e2=torch.std(e2_tensor)                
sd_einf=torch.std(einf_tensor)
sd_time=torch.std(time_tensor)
print("\n===========================")
print(
    f"L2 Error = {mean_l2.item():.7f} ± {sd_l2.item():.7f}"
)

print(
    f"L infinity Error = {mean_linf.item():.7f} ± {sd_linf.item():.7f}"
)

print(
    f"Training Time = {mean_time.item():.4f} ± {sd_time.item():.4f} seconds"
)
print(
    f"e2 Error = {mean_e2.item():.7f} ± {sd_e2.item():.7f}"
)

print(
    f"e infinity Error = {mean_einf.item():.7f} ± {sd_einf.item():.7f}"
)
print(
    f"Final Loss = {mean_loss.item():.7f} ± {sd_loss.item():.7f}"
)



