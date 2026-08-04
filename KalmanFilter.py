import torch
import numpy as np

class KalmanFilter:

    def __init__(self,status_vector,measurement_vector):
        self.n=len(status_vector) #number of status variables that we are going to track
        self.m=len(measurement_vector)#number of measurement variables that given from detector
        self.X = np.array(status_vector, dtype=np.float32).reshape(self.n, 1)
        self.Z = np.array(measurement_vector, dtype=np.float32).reshape(self.m, 1)  
        self.F=np.zeros((self.n,self.n))#Transition matrix
        self.H=np.zeros((self.m,self.n))#measurement vector for pred
        self.K=np.zeros((self.n,self.m))#Kalman Gain Matrix
        self.P=np.zeros((self.n,self.n)) #Error Covariance Matrix
        self.R=np.zeros((self.m,self.m))#Measurement Noise Covariance Matrix
        self.Q=np.zeros((self.n,self.n))# Process Noise Covariance Matrix
        self.I=np.eye(self.n,self.n)#Identity Matrix
        self.Y=np.zeros((self.m,1))#loss_vector/ Innovation Vector
        self.S=np.zeros((self.m,self.m))#Innovation Covariance Matrix
        self.initialization(elapsed_time=1)

    def input_check(self,input):
        if isinstance(input,np.ndarray):
            return input
        elif isinstance(input,torch.Tensor):
            return input.cpu().numpy()
        else :
            raise TypeError("Input must be ndarray or tensor at least.")

    def initialize_X(self):
        for i in range(self.n):
            if i < self.m:
                self.X[i, 0] = self.Z[i, 0]
            else:
                self.X[i, 0] = 0.0

    def initialize_P(self):
        for i in range(len(self.P)):
            self.P[i][i]=10 if i<self.m else 250

    def initialize_R(self):
        for i in range(len(self.R)):
            self.R[i][i]=200

    def initialize_Q(self):
        for i in range(len(self.Q)):
            self.Q[i][i]=0.1 if i<self.m else 0.08

    def initialize_F(self,elapsed_time):
        for i in range(len(self.F)):
            self.F[i][i]=1
            if i<len(self.F)-self.m:
                self.F[i][i+self.m]=elapsed_time 

    def initialize_H(self):
        for i in range(len(self.H)):
            self.H[i][i]=1
    
    def initialization(self,elapsed_time):
        self.initialize_X()
        self.initialize_P()
        self.initialize_R()
        self.initialize_Q()
        self.initialize_F(elapsed_time=elapsed_time)
        self.initialize_H()
        
    def prediction(self,elapsed_time):
        self.initialize_F(elapsed_time=elapsed_time)
        self.X=np.dot(self.F,self.X)
        self.P=np.dot(np.dot(self.F,self.P),np.transpose(self.F))+self.Q
        return self.X

    def update(self,measurement):
        self.Z = self.input_check(measurement).reshape(self.m, 1)
        self.Y=self.Z-(np.dot(self.H,self.X))
        self.S=np.dot(np.dot(self.H,self.P),np.transpose(self.H))+self.R
        self.K=np.dot(np.dot(self.P,np.transpose(self.H)),np.linalg.inv(self.S))
        X=self.X+(np.dot(self.K,self.Y))
        self.X=X
        P=np.dot(self.I-np.dot(self.K,self.H),self.P)
        self.P=P
        return self.X

    def main(self,measurement=None , elapsed_time=1):
        if measurement is None:
            return self.prediction(elapsed_time=elapsed_time)
        else:
            self.prediction(elapsed_time=elapsed_time)
            return self.update(measurement=measurement)

    def __call__(self,measurement=None,elapsed_time=1.0):
        return self.main(measurement,elapsed_time)
                


    

        
    