import os
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from scipy.stats import gaussian_kde

import torch
import torch.nn as nn
import torch.optim as optim
import random

seed = 17
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def train_ovr_with_visualization(base_path, show_loss_graphs):

    player_name = base_path.replace("_Stretch", "").replace("_", " ")
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode = True)

    def extract_keypoints(image_path):
        image = cv2.imread(image_path)
        if image is None:
            return None

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        # this occurs if landmarks are not detected in the image, potentially due to poor lighting
        if not results.pose_landmarks:
            return None

        # extract keypoints from pose
        keypoints = []
        for landmark in results.pose_landmarks.landmark:
            keypoints.extend([landmark.x, landmark.y, landmark.z])

        return np.array(keypoints)

    def normalize_pose(keypoints):
        keypoints = keypoints.reshape(-1, 3)

        # first part of keypoint normalization, centering using the left and right hip values
        left_hip = keypoints[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = keypoints[mp_pose.PoseLandmark.RIGHT_HIP.value]
        center = (left_hip + right_hip) / 2.0
        keypoints[:, :2] -= center[:2]

        # second part of keypoint normalization, using the shoulder midpoint to ensure proper scale
        left_shoulder = keypoints[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = keypoints[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        shoulder_mid = (left_shoulder + right_shoulder) / 2.0
        scale = np.linalg.norm(shoulder_mid[:2]) + 1e-6
        keypoints[:, :2] /= scale

        return keypoints.flatten()
    
    def plot_skeleton(keypoints, joint_importance = None, alpha = 1.0, linewidth = 2):
        keypoints = keypoints.reshape(-1, 3)
        # extracts the list of all connections between joints
        connections = mp.solutions.pose.POSE_CONNECTIONS
        
        # we hold onto the inverted y as that will match the image coordinates later on
        x = keypoints[:, 0]
        y = -keypoints[:, 1] 

        for connection in connections:
            point1 = keypoints[connection[0]]
            point2 = keypoints[connection[1]]

            plt.plot(
                [point1[0], point2[0]],
                [-point1[1], -point2[1]],
                color = "gray",
                linewidth = linewidth,
                alpha = alpha
            )

        # if joint importance is provided, use it
        if joint_importance is not None:
            joint_importance = np.array(joint_importance)

            # normalize joint importance values from 0 to 1 for plotting, with a small addition to the denominator to ensure no division by zero
            normalized_importance = (joint_importance - joint_importance.min()) / (joint_importance.max() - joint_importance.min() + 1e-6)

            # plot points on each of the joints, with larger points for more important joints
            scatter = plt.scatter(x, y, c = normalized_importance, cmap="coolwarm", s = 80 + 120 * normalized_importance, alpha = 0.9)

            # provide colorbar for reference
            plt.colorbar(scatter, label = "Joint Importance")


    def compute_mean_pose(X_subset):
        return np.mean(X_subset, axis = 0)

    # load dataset
    X, y, class_names = [], [], []

    # iterates over each folder within a pitcher's folder, where each folder represents a pitch type
    for idx, folder_name in enumerate(sorted(os.listdir(base_path))):
        folder_path = os.path.join(base_path, folder_name)

        # skip over non-folders
        if not os.path.isdir(folder_path):
            continue

        # add current folder name to list of class_names
        class_names.append(folder_name)

        # iterates over each image in folder
        for file in os.listdir(folder_path):
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            
            # extract keypoint from current image
            path = os.path.join(folder_path, file)
            kp = extract_keypoints(path)

            # if keypoints are returned, perform normalization and append keypoints to X and class index to y
            if kp is not None:
                kp = normalize_pose(kp)
                X.append(kp)
                y.append(idx)

    # convert X and y to NumPy arrays
    X = np.array(X)
    y = np.array(y)

    # quick check for how many images had detected keypoints and list out pitch types (class names)
    print("Dataset:", X.shape)
    print("Classes:", class_names)

    # iterate over all classes, building a one versus rest classifier for each class
    for target_class in range(len(class_names)):

        print('\n')
        print(f"{class_names[target_class]} vs Rest")

        # creates a binary variable that says whether or not that image is in the target class
        y_binary = (y == target_class).astype(int)

        # calculate the baseline accuracy, which we define as the proportion of the data the larger class makes up (either p or 1-p, whichever is bigger)
        p = np.mean(y_binary)
        baseline = max(p, 1 - p)

        print(f"Class proportion: {p:.3f}")
        print(f"Baseline accuracy: {baseline:.3f}")

        # split X into target and rest
        X_target = X[y_binary == 1]
        X_rest = X[y_binary == 0]

        # stratified train/test split, 30% test
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y_binary, test_size = 0.3, random_state = 17, stratify = y_binary)
        
        # stratified train/val split, intended to break up the 70% outside of test into 56% train, 14% val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size = 0.2, random_state = 42, stratify = y_train_full)
        

        # standardize features in X
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # turn all datasets into PyTorch tensor structures
        X_train = torch.tensor(X_train, dtype = torch.float32)
        X_test = torch.tensor(X_test, dtype = torch.float32)
        X_val = torch.tensor(X_val, dtype = torch.float32)
        y_val = torch.tensor(y_val, dtype = torch.float32).unsqueeze(1)
        y_train = torch.tensor(y_train, dtype = torch.float32).unsqueeze(1)
        y_test = torch.tensor(y_test, dtype = torch.float32).unsqueeze(1)

        # binary MLP classifier
        class BinaryMLP(nn.Module):
            def __init__(self, input_size):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(input_size, 128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 1)
                )

            def forward(self, x):
                return self.net(x)

        model = BinaryMLP(X.shape[1])

        p_train = y_train.mean().item()
        if p_train == 0 or p_train == 1:
            continue

        # we use weighted BCEWithLogits loss due to this being a binary problem (we would use cross-entropy loss if it were multi-class)
        pos_weight = torch.tensor([(1 - p_train) / p_train])
        criterion = nn.BCEWithLogitsLoss(pos_weight = pos_weight)

        # set up for Adam optimizer
        optimizer = optim.Adam(model.parameters(), lr = 0.001, weight_decay = 1e-4)

        train_losses = []
        val_losses = []
        # we perform 40 training epochs with no early stopping, in this project we are not worried about overfitting, as fixating on small
        # details rather than building a very generalizable model actually is beneficial in terms of identifying pitch tipping
        for epoch in range(40):
            model.train()
            outputs = model(X_train)
            loss = criterion(outputs, y_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            # evaluation mode for validation
            model.eval()

            # perform validation on validation set
            with torch.no_grad():
                val_logits = model(X_val)
                val_probs = torch.sigmoid(val_logits)
                val_preds = (val_probs > 0.5).float()
                val_loss = criterion(val_logits, y_val)

            val_losses.append(val_loss)

            val_acc = (val_preds == y_val).float().mean().item()

            print(f"Epoch {epoch+1} | Train Loss: {loss.item():.4f} | Val Acc: {val_acc:.4f}")

        if show_loss_graphs:
            plt.figure(figsize = (8, 5))

            plt.plot(train_losses, label = "Train Loss")
            plt.plot(val_losses, label = "Validation Loss")

            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title(f"{player_name} - {class_names[target_class]} vs Rest: Training vs Validation Loss")
            plt.savefig(f"{player_name} - {class_names[target_class]} vs Rest Training vs Validation Loss.png")
            plt.legend()

            plt.show()

        # perform evaluation on test set
        model.eval()
        with torch.no_grad():
            logits = model(X_test)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

        y_true = y_test.numpy().flatten()
        y_pred = preds.numpy().flatten()

        # calculate metrics such as accuracy, precision, recall, and f1 score, and build a confusion matrix
        accuracy = (y_pred == y_true).mean()
        precision = precision_score(y_true, y_pred, zero_division = 0)
        recall = recall_score(y_true, y_pred, zero_division = 0)
        f1 = f1_score(y_true, y_pred, zero_division = 0)
        cm = confusion_matrix(y_true, y_pred)

        print(f"\nAccuracy: {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"F1 Score: {f1:.3f}")

        print("\nConfusion Matrix:")
        print(cm)

        # the most important metric, improvement over the baseline accuracy, as large improvements over the baseline can potentially indicate pitch tipping
        improvement = accuracy - baseline    
        print(f"\nImprovement over baseline: {accuracy - baseline:.3f}")

        # if we have an improvement of > 5% for a single classifier, the following loop performs graphical analysis and visualization
        if improvement > 0.05:
            # calculate the mean pose for target class and rest class
            mean_target = compute_mean_pose(X_target)
            mean_rest = compute_mean_pose(X_rest)

            # calculate standard deviation of each feature
            std_target = X_target.std(axis = 0)
            std_rest = X_rest.std(axis = 0)
            
            # build an effect metric that looks at difference in mean between target and rest, normalizing by sum of standard deviations
            effect = np.abs(mean_target - mean_rest) / (0.5*(std_target + std_rest))
            effect = effect.reshape(-1, 3)
            joint_effect = effect[:, :2].mean(axis = 1)

            # extract joint names and replace LEFT and RIGHT with L and R for graphical purposes
            joint_names = [lm.name for lm in mp_pose.PoseLandmark]
            shortened_joint_names = [name.replace("LEFT_", "L_").replace("RIGHT_", "R_") for name in joint_names]

            # plots a bar graph showing normalized joint importance for all 33 keypoints in this classifier
            plt.figure(figsize = (12, 5))
            plt.bar(shortened_joint_names, joint_effect)
            plt.xticks(rotation = 90)
            plt.ylabel("Joint Importance Value")
            plt.title(f"{player_name} - {class_names[target_class]} vs Rest Joint Importance")
            plt.tight_layout()
            plt.savefig(f"{player_name} - {class_names[target_class]} vs Rest Joint Importance.png")
            plt.show()

            # plot the joint importance values as a skeleton, to visualize which body parts have the highest importance
            plt.figure(figsize = (6, 6))
            plot_skeleton(mean_target, joint_effect)
            plt.title(f"{player_name} - {class_names[target_class]} vs Rest: Joint Importance Skeleton")
            plt.axis('equal')
            plt.savefig(f"{player_name} - {class_names[target_class]} vs Rest Joint Importance Skeleton.png")
            plt.show()

            # extract the joint of highest importance
            top_joint = np.argmax(joint_effect)
            top_joint_name = joint_names[top_joint]
            X_reshaped = X.reshape(len(X), -1, 3)

            # separate target and rest for the most important joint
            target = X_reshaped[y == target_class, top_joint] 
            rest   = X_reshaped[y != target_class, top_joint] 

            dims = ['X', 'Y', 'Z']

            fig, axes = plt.subplots(1, 3, figsize = (12, 4))

            # plots each dimension individually for target class versus rest using Gaussian KDE plot
            for i, ax in enumerate(axes):
                # extracts current dimension from target and rest
                current_dimension_target = target[:, i]
                current_dimension_rest = rest[:, i]

                # outlier clipping, removes highest and lowest values
                def clip(x):
                    return np.clip(x, np.percentile(x, 1), np.percentile(x, 99))

                # clips outliers
                current_dimension_target = clip(current_dimension_target)
                current_dimension_rest = clip(current_dimension_rest)

                # Gaussian KDE for target and rest
                kde_target = gaussian_kde(current_dimension_target)
                kde_rest = gaussian_kde(current_dimension_rest)

                # set min and max values in the dimension for the plot
                x_min = min(current_dimension_target.min(), current_dimension_rest.min())
                x_max = max(current_dimension_target.max(), current_dimension_rest.max())

                # set plot spacing
                xs = np.linspace(x_min, x_max, 200)

                ax.plot(xs, kde_target(xs), label = class_names[target_class])
                ax.plot(xs, kde_rest(xs), linestyle = '--', label = "Rest")

                ax.set_title(f"{dims[i]} (Joint {top_joint})")
                ax.set_xlabel(dims[i])
                ax.set_ylabel("Density")

            # single legend for all subplots
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc = "upper right")

            plt.suptitle(f"{player_name} - Joint {top_joint} ({top_joint_name}) Distributions by Dimension: {class_names[target_class]} vs Rest")
            plt.tight_layout()
            fig.savefig(f"{player_name} - Joint {top_joint} ({top_joint_name}) Distributions by Dimension {class_names[target_class]} vs Rest.png")
            plt.show()


# main running loop, asks for user input for which player to analyze and runs the full training, validation, and evaluation for that pitcher
players_in_dataset = ["Ryan Bailey", "Cristofer Cespedes", "Logan Hastings", "Andrew Koshy", "Nic Morlang", "Brayden Ryan", "Evan Smith", "Lance Williams", "Jake Yeager"]
print("Players available for pitch tipping analysis:")
for name in players_in_dataset:
    print(f"- {name}")
player_search = input("Which player would you like to analyze? ")
loss_graph = input("Would you like to show/save the training/validation loss graphs of each classifier? ")
if player_search in players_in_dataset:
    folder = player_search.strip().replace(" ", "_") + "_Stretch"
    if loss_graph.lower() == "yes":
        train_ovr_with_visualization(folder, True)
    else:
        train_ovr_with_visualization(folder, False)
else:
    raise ValueError(f"{player_search} is not included in the dataset")