import torch


def federated_averaging(global_model, client_weights):

    global_dict = global_model.state_dict()

    for key in global_dict.keys():

        # Only average floating point tensors
        if global_dict[key].dtype in [torch.float32, torch.float64]:

            global_dict[key] = torch.stack(
                [client_weights[i][key].float() for i in range(len(client_weights))]
            ).mean(0)

        else:
            # For integer tensors like num_batches_tracked
            global_dict[key] = client_weights[0][key]

    global_model.load_state_dict(global_dict)

    return global_model