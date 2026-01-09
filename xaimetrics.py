#Date: Dec 11, 2024
#Author: Sonal Allana
#Description: Calculation of different XAI faithfulness scores 
import quantus
import numpy as np
import faithfulness_correlation
import faithfulness_estimate

class xai_metrics():
    scores_faithfulnesscorrelation = 0
    scores_faithfulnessestimate = 0
    scores_sufficiency = 0
    
    def __init__(self):
        self.scores_faithfulnesscorrelation = 0
        self.scores_faithfulnessestimate = 0
        self.scores_sufficiency = 0
    
    def calculateXaiMetrics(self,baselinemodel,X_adv_test,Y_adv_test,attributions_test):
        """Calculates 3 different faithfulness metrics
        
        Args: 
        baselinemodel: model for determination of XAI metrics
        X_adv_test: X values of samples
        Y_adv_test: Y values of samples
        attributions_test: feature scores
        
        Returns: None
        
        """
        self.getFaithfulnessCorrelation(baselinemodel,X_adv_test,Y_adv_test,attributions_test)
        self.getFaithfulnessEstimate(baselinemodel,X_adv_test,Y_adv_test,attributions_test)  
        self.getSufficiency(baselinemodel,X_adv_test,Y_adv_test,attributions_test) #Works
        
    def getFaithfulnessCorrelation(self,baselinemodel,X_adv_test,Y_adv_test,attributions_test):
        """Calculates faithfulness correlation and prints
        
        Args: 
        baselinemodel: model for determination of XAI metrics
        X_adv_test: X values of samples
        Y_adv_test: Y values of samples
        attributions_test: feature scores
        
        Returns: None        
        """
        self.scores_faithfulnesscorrelation = faithfulness_correlation.FaithfulnessCorrelation(
                return_aggregate=True,
                subset_size=1,
                           disable_warnings=False,
                           display_progressbar=True,
                           abs=True, normalise=True,
                           perturb_baseline="mean"
                           )(model=baselinemodel,
                             x_batch=X_adv_test,
                             y_batch=Y_adv_test,
                             a_batch=attributions_test)
        print("Faithfulness Correlation - aggregate score: ", self.scores_faithfulnesscorrelation)
    
    def getFaithfulnessEstimate(self,baselinemodel,X_adv_test,Y_adv_test,attributions_test):
        """Calculates faithfulness estimate and prints
        
        Args: 
        baselinemodel: model for determination of XAI metrics
        X_adv_test: X values of samples
        Y_adv_test: Y values of samples
        attributions_test: feature scores
        
        Returns: None      
        """
        self.scores_faithfulnessestimate = faithfulness_estimate.FaithfulnessEstimate(
                   return_aggregate=True,
                   disable_warnings=False,
                   display_progressbar=True,
                   abs=True, normalise=True,
                   perturb_baseline="mean"
                   )(model=baselinemodel,
                     x_batch=X_adv_test,
                     y_batch=Y_adv_test,
                     a_batch=attributions_test)
        print("Faithfulness Estimate - aggregate score: ", self.scores_faithfulnessestimate)

    def getSufficiency(self,baselinemodel,X_adv_test,Y_adv_test,attributions_test):
        """Calculates sufficiency and prints
        
        Args: 
        baselinemodel: model for determination of XAI metrics
        X_adv_test: X values of samples
        Y_adv_test: Y values of samples
        attributions_test: feature scores
        
        Returns: None     
        """
        self.scores_sufficiency = quantus.Sufficiency(
                       return_aggregate=True,
                       disable_warnings=False,
                       display_progressbar=True,
                       )(model=baselinemodel,
                         x_batch=X_adv_test,
                         y_batch=Y_adv_test,
                         a_batch=attributions_test)
        print("Sufficiency - aggregate score: ", self.scores_sufficiency)
        
def getSamples(x_adv_test):
    """Creates a batch of samples
        
        Args: 
        x_adv_test: np array for creating a batch of samples
        
        Returns: A list consisting of samples     
        """
    batch_size = 128
    indices = np.arange(np.size(x_adv_test,0)) 
    samples=[]
    np.random.shuffle(indices) 
    for i in indices:
        samples.append(i)
        if len(samples)==batch_size:
            break
    return samples