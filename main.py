import time
import json
import pickle
from utils import evaluate_clustering_result
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


def cluster_data(features_file, min_cluster_size, iterations):
    # todo: implement this function
    C={} #keeps clusters raw
    CC={} #keeps clusters and centriods ONLY
    cluster_count=0
    miniSim = 0.82
    currCluster=0
    with open(features_file,'rb') as file:
        data=pickle.load(file)

    for n1, vec1 in data.items():
        #print(n1)

        maxSim={"name": '', "value": 0}
        for each in CC:
            vec1 = np.array(data[n1]).reshape(1, -1)
            vec2 = np.array(CC[each]).reshape(1, -1)
            similarity = cosine_similarity(vec1, vec2)[0][0]
            if similarity>miniSim:
                C[each].append(n1)
                break

        for n2, vec2 in data.items():
            if n1!=n2:
                vec1 = np.array(data[n1]).reshape(1, -1)
                vec2 = np.array(data[n2]).reshape(1, -1)
                similarity = cosine_similarity(vec1, vec2)[0][0]
                if similarity > maxSim["value"]:
                    maxSim["name"]=n2
                    maxSim["value"]=similarity
                    if maxSim["value"]>=miniSim:
                        break

        currNode=maxSim["name"]##MAKE SURE TO CHANGE THIS LATER


        if maxSim["value"]<miniSim:
           C[cluster_count] = [n1]
           C[cluster_count].append(currNode)
           CC[cluster_count] = vec1
           cluster_count += 1

           ##Check if N2 in C
        flag=False
        for number, list in C.items():
            for name in list:
                if name == currNode:
                    flag=True
                    currCluster = number





        if flag==True:
            C[currCluster].append(n1)  ##Find the correct cluster. Add n1 to it.

            AVGlist = np.array([data[name] for name in C[currCluster]])
            newCentroid = np.mean(AVGlist, axis=0).reshape(1,-1)
            CC[currCluster]=newCentroid

        else:
            C[cluster_count] = [n1]
            C[cluster_count].append(currNode)
            CC[cluster_count] = vec1
            cluster_count += 1


    C = {key: value for key, value in C.items() if len(value) >= min_cluster_size}

    print(f'starting clustering images in {features_file}')

    cluster2filenames = dict(C)

    return cluster2filenames


if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    result = cluster_data(config['features_file'],
                          config['min_cluster_size'],
                          config["max_iterations"])

    evaluation_scores = evaluate_clustering_result(config['labels_file'], result)  # implemented
    print(f'total time: {round(time.time()-start, 0)} sec')

