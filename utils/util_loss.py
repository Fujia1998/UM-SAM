import torch
import torch.nn as nn
import torch.nn.functional as F



def get_one_hot_label(input_tensor, num_class=2, data_type='float'):
    shape = input_tensor.shape
        
    if len(shape) == 4:
        output_tensor = torch.nn.functional.one_hot(input_tensor[:,0], num_class).permute(0,3,1,2)
    elif len(shape) == 5:
        output_tensor = torch.nn.functional.one_hot(input_tensor[:,0], num_class).permute(0,4,1,2,3)
    else:
        raise ValueError("dimension of data can only be 4 or 5: {0:}".format(len(shape)))
    
    if data_type == 'float':
        output_tensor = output_tensor.float()
    elif data_type == 'double':
        output_tensor = output_tensor.double()
    else:
        raise ValueError("data type can only be float or double: {0:}".format(data_type))
    
    return output_tensor
    
def reshape_tensor_to_2D(input_tensor):
    tensor_dim = len(input_tensor.shape)
    num_class = input_tensor.shape[1]
    if tensor_dim == 4:
        output_tensor = input_tensor.permute(0, 2, 3, 1)
    elif tensor_dim == 5:
        output_tensor = input_tensor.permute(0, 2, 3, 4, 1)
    else:
        raise ValueError("dimension of data can only be 4 or 5: {0:}".format(tensor_dim))
        
    output_tensor = torch.reshape(output_tensor, (-1, num_class))
    return output_tensor


class CELoss(nn.Module):
    def __init__(self, softmax=True, num_class=2):
        super().__init__()
        self.softmax = softmax
        self.num_class = num_class
    
    def forward(self, predict, targets):
        if self.softmax:
            predict =  (F.softmax(predict, dim=1) + 1e-6)
        targets = get_one_hot_label(targets, self.num_class)
        
        predict = reshape_tensor_to_2D(predict)
        targets = reshape_tensor_to_2D(targets)
        
        predict = predict * 0.999 + 5e-4
        ce = - targets * torch.log(predict)
        ce = torch.sum(ce, dim=1)
        ce = torch.mean(ce)
        return ce