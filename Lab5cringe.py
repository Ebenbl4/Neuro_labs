import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch 
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt

def main(num_epochs = 30, batch_size = 10, show_examples = False, opt = 0, rate = 0.01, decay = False, momentum1 = 0):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    data_transforms = transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = torchvision.datasets.ImageFolder(root='./data/train',
                                                     transform=data_transforms)
    test_dataset = torchvision.datasets.ImageFolder(root='./data/test',
                                                 transform=data_transforms)

    class_names = train_dataset.classes

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, 
                                        shuffle=True,  num_workers=0)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, 
                                        shuffle=False, num_workers=0) 

    net = torchvision.models.alexnet(pretrained=True)

    for param in net.parameters():
        param.requires_grad = False

    num_classes = 3
    new_classifier = net.classifier[:-1]
    new_classifier.add_module('fc', nn.Linear(4096, num_classes))
    net.classifier = new_classifier
    net = net.to(device)

    lossFn = nn.CrossEntropyLoss()
    if decay == False:
        decay_value = 0
    else:
        decay_value = 0.0001
    if opt == 0: 
        optimizer = torch.optim.SGD(net.parameters(), lr=rate, momentum=momentum1, weight_decay=decay_value)
    elif opt == 1:
        optimizer = torch.optim.Adam(net.parameters(), lr=rate, weight_decay=decay_value)

    import time
    t = time.time()
    save_loss = []
    
    for epoch in range(num_epochs):
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            outputs = net(images)
            loss = lossFn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            save_loss.append(loss.item())
            if i%100 == 0:
                print(f"Эпоха [{epoch+1}/{num_epochs}] | Шаг [{i+1}/{len(train_loader)}] | Loss: {loss.item():.6f}")

    print(f'Время обучения: {time.time() - t:.2f} секунд')
    
    if opt == 0:
        opt_name = f"SGD (lr={rate}, momentum={momentum1}, weight_decay={decay_value})"
    elif opt == 1:
        opt_name = f"Adam (lr={rate}, weight_decay={decay_value})"
    
    correct_predictions = 0
    num_test_samples = len(test_dataset)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            pred = net(images)
            _, pred_class = torch.max(pred.data, 1)
            correct_predictions += (pred_class == labels).sum().item()
            
    accuracy = 100 * correct_predictions / num_test_samples
    print(f'Результаты модели: {opt_name} | Epochs: {num_epochs} | Batch size: {batch_size} | Accuracy: {accuracy:.2f}%')
    
    plt.figure()
    plt.plot(save_loss, label='Loss', color='blue')
    plt.title('График изменения ошибки (Loss) во время обучения\n' f'{opt_name} | Epochs: {num_epochs} | Batch size: {batch_size} | Accuracy: {accuracy:.2f}', fontsize=14, pad=20)
    plt.xlabel('Номер батча', fontsize=12)
    plt.ylabel('Значение ошибки', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()
    
    class_samples = {i: [] for i in range(num_classes)}
    if show_examples == True:
        for images, labels in test_loader:
            for img, label in zip(images, labels):
                if len(class_samples[label.item()]) < 5:
                    class_samples[label.item()].append(img)
            
            if all(len(v) >= 5 for v in class_samples.values()):
                break
    
        plt.figure(figsize=(15, 9))
        plt.suptitle('Примеры изображений из тестового набора', fontsize=16, y=0.98)
        
        for class_idx in range(num_classes):
            for i in range(5):
                plt.subplot(num_classes, 5, class_idx * 5 + i + 1)
                img = class_samples[class_idx][i].numpy().transpose((1, 2, 0))
                
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = std * img + mean
                img = np.clip(img, 0, 1)
                
                plt.imshow(img)
                plt.title(f"Class: {class_names[class_idx]}")
                plt.axis('off')
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

if __name__ == '__main__':
    main(show_examples=True)
    # main(rate=0.001)
    # main(rate=0.0001)
    # main(rate=0.001, momentum1=0.9)
    # main(rate=0.0001, momentum1=0.9)
    # main(rate=0.001, momentum1=0.6)
    # main(rate=0.0001, momentum1=0.6)
    # main(rate=0.001, decay=True)
    # main(rate=0.0001, decay=True)
    # main(rate=0.001, momentum1=0.9, decay=True)
    # main(rate=0.0001, momentum1=0.9, decay=True)
    # main(rate=0.001, momentum1=0.6, decay=True)
    # main(rate=0.0001, momentum1=0.6, decay=True)
    # main(opt=1)
    # main(opt=1, rate=0.001)
    # main(opt=1, rate=0.0001)
    # main(opt=1, decay=True)
    # main(opt=1, rate=0.001, decay=True)
    # main(opt=1, rate=0.0001, decay=True)


    
    
    