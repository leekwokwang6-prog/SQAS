
task_configs = {
    'Heisenberg_8':
        {'qubit': 8,
         'layer': 10,
         'Hamiltonian': {'pbc': True, 'hzz': 1, 'hxx': 1, 'hyy': 1, 'hx': 0, 'hy': 0, 'hz': 1, 'sparse': False},
         },
    'TFIM_8':
        {'qubit': 8,
         'layer': 10,
         'Hamiltonian': {'pbc': True, 'hzz': 1, 'hxx': 0, 'hyy': 0, 'hx': 1, 'hy': 0, 'hz': 0, 'sparse': False},
         },
}

device = {
          'grid_16q': # a grid topology with 8 qubits
              {'n_qubit': 16,
               'gate_set': ['cz', 'rz', 'ry'],
               'connectivity': [[0, 1], [0, 4], [1, 2], [2, 3], [2, 6], [3, 7], [4, 5], [4, 8], [5, 6], [5, 9], [6, 7],
                                [7, 11], [8, 9], [8, 12], [9, 10], [9, 13], [10, 11], [12, 13], [13, 14]],
              }
}

def get_input_dim(device_name):
    '''
    :return: dim of node feature
    '''
    input_dim = device[device_name]['n_qubit'] + len(device[device_name]['gate_set']) + 2
    return input_dim

def get_predictor_setting():
    '''
    latent_feature_dim must equal gcn's output_dim
    '''

    predictor_setting = {"latent_feat_dim": 16,
                         'hidden_dim': 128,
                         'num_layers': 2,
                         'dropout': 0.7}
    return predictor_setting




