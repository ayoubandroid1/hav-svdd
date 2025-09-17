import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ConvLSTMCell(nn.Module):
    """Convolutional LSTM cell for spatial-temporal features"""
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, 
                             kernel_size, padding=padding, bias=True)
        
    def forward(self, x, hidden_state):
        h_cur, c_cur = hidden_state
        combined = torch.cat([x, h_cur], dim=1)
        combined_conv = self.conv(combined)
        
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

class VariationalAutoEncoder(nn.Module):
    """Variational Autoencoder with reparameterization trick"""
    def __init__(self, input_size, latent_dim=32):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(128, 64)
        )
        
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, input_size),
            nn.Tanh()
        )
        
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
        
    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z

class TransformerAutoEncoder(nn.Module):
    """Transformer-based autoencoder with self-attention"""
    def __init__(self, seq_len, input_size, d_model=128, nhead=8, num_layers=3):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Input projection
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(seq_len, d_model) * 0.1)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, d_model//4),
            nn.ReLU(),
            nn.Linear(d_model//4, d_model)
        )
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(d_model, input_size)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # Input projection and positional encoding
        x_proj = self.input_proj(x)
        x_pos = x_proj + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # Encode
        encoded = self.transformer_encoder(x_pos)
        
        # Bottleneck
        bottleneck_out = self.bottleneck(encoded)
        
        # Decode
        decoded = self.transformer_decoder(bottleneck_out, encoded)
        
        # Output projection
        output = self.output_proj(decoded)
        
        return output, encoded, bottleneck_out

class AdvancedLSTMGRUAutoEncoder(nn.Module):
    """Enhanced LSTM-GRU with multiple advanced techniques"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Multi-scale LSTM encoders
        self.lstm_small = nn.LSTM(input_size, hidden_size//2, num_layers//2, 
                                 batch_first=True, dropout=dropout, bidirectional=True)
        self.lstm_large = nn.LSTM(input_size, hidden_size, num_layers, 
                                 batch_first=True, dropout=dropout, bidirectional=True)
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_size + hidden_size*2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Self-attention with multiple heads
        self.self_attention = nn.MultiheadAttention(
            hidden_size, num_heads=16, dropout=dropout, batch_first=True
        )
        
        # Residual GRU decoder layers
        self.gru_layers = nn.ModuleList([
            nn.GRU(hidden_size, hidden_size, 1, batch_first=True, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # Layer normalization for each GRU layer
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(num_layers)
        ])
        
        # Adversarial component for better representations
        self.discriminator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_size//2, 1),
            nn.Sigmoid()
        )
        
        # Output projections
        self.output_proj = nn.Linear(hidden_size, input_size)
        self.uncertainty_head = nn.Linear(hidden_size, input_size)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # Multi-scale LSTM encoding
        lstm_small_out, _ = self.lstm_small(x)
        lstm_large_out, _ = self.lstm_large(x)
        
        # Feature fusion
        combined_features = torch.cat([lstm_small_out, lstm_large_out], dim=-1)
        fused_features = self.feature_fusion(combined_features)
        
        # Self-attention
        att_out, att_weights = self.self_attention(fused_features, fused_features, fused_features)
        
        # Residual GRU decoding
        gru_out = att_out
        for gru_layer, layer_norm in zip(self.gru_layers, self.layer_norms):
            residual = gru_out
            gru_out, _ = gru_layer(gru_out)
            gru_out = layer_norm(gru_out + residual)  # Residual connection
        
        # Adversarial component
        adv_score = self.discriminator(gru_out.mean(dim=1))
        
        # Output with uncertainty
        reconstructed = self.output_proj(gru_out)
        uncertainty = torch.sigmoid(self.uncertainty_head(gru_out))
        
        return reconstructed, att_weights, gru_out, adv_score, uncertainty

class EnhancedAnomalyDetector:
    """Enhanced multi-model anomaly detector"""
    
    def __init__(self, input_shape, seq_length=28):
        self.input_shape = input_shape
        self.seq_length = seq_length
        
        if len(input_shape) == 3:  # Image data
            channels, height, width = input_shape
            self.input_size = width
        else:  # Tabular data
            self.input_size = input_shape[0] // seq_length
        
        # Multiple autoencoder models
        self.lstm_gru_model = AdvancedLSTMGRUAutoEncoder(self.input_size).to(device)
        self.vae_model = VariationalAutoEncoder(seq_length * self.input_size).to(device)
        self.transformer_model = TransformerAutoEncoder(seq_length, self.input_size).to(device)
        
        # Gaussian Mixture Model for latent space anomaly detection
        self.gmm = GaussianMixture(n_components=3, random_state=42)
        
        # Memory bank for prototype-based detection
        self.memory_bank = []
        self.memory_size = 1000
        
        # Statistical models for ensemble
        self.statistical_thresholds = {}
    
    def _prepare_sequence(self, data):
        """Convert data to sequence format"""
        if len(data.shape) == 4:  # Batch of images
            batch_size, channels, height, width = data.shape
            if channels > 1:
                data = data.mean(dim=1)
            return data.squeeze(1) if len(data.shape) > 3 else data
        else:
            batch_size, features = data.shape
            return data.view(batch_size, self.seq_length, -1)
    
    def _prepare_flat(self, data):
        """Prepare data for VAE (flat format)"""
        seq_data = self._prepare_sequence(data)
        return seq_data.view(seq_data.size(0), -1)
    
    def reset_models(self):
        """Reset all models"""
        self.lstm_gru_model = AdvancedLSTMGRUAutoEncoder(self.input_size).to(device)
        self.vae_model = VariationalAutoEncoder(self.seq_length * self.input_size).to(device)
        self.transformer_model = TransformerAutoEncoder(self.seq_length, self.input_size).to(device)
        self.gmm = GaussianMixture(n_components=3, random_state=42)
        self.memory_bank = []
        self.statistical_thresholds = {}
    
    def train(self, train_loader, epochs=30, lr=1e-3, verbose=True):
        """Train all models with advanced techniques"""
        
        # Optimizers for each model
        opt_lstm = torch.optim.AdamW(self.lstm_gru_model.parameters(), lr=lr, weight_decay=1e-4)
        opt_vae = torch.optim.AdamW(self.vae_model.parameters(), lr=lr*0.8, weight_decay=1e-4)
        opt_transformer = torch.optim.AdamW(self.transformer_model.parameters(), lr=lr*0.6, weight_decay=1e-4)
        
        # Schedulers
        sched_lstm = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_lstm, T_0=10, T_mult=2)
        sched_vae = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_vae, T_0=10, T_mult=2)
        sched_transformer = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_transformer, T_0=10, T_mult=2)
        
        all_models = [self.lstm_gru_model, self.vae_model, self.transformer_model]
        for model in all_models:
            model.train()
        
        # Collect features for GMM and memory bank
        all_features = []
        
        for epoch in range(epochs):
            epoch_losses = {'lstm': 0, 'vae': 0, 'transformer': 0}
            
            for batch_data, _ in train_loader:
                batch_data = batch_data.to(device)
                seq_data = self._prepare_sequence(batch_data)
                flat_data = self._prepare_flat(batch_data)
                
                # Train LSTM-GRU model
                opt_lstm.zero_grad()
                recon_lstm, att_weights, hidden_states, adv_score, uncertainty = self.lstm_gru_model(seq_data)
                
                lstm_recon_loss = F.mse_loss(recon_lstm, seq_data, reduction='none')
                lstm_uncertainty_loss = torch.mean(lstm_recon_loss * (1 - uncertainty) + uncertainty)
                lstm_adv_loss = F.binary_cross_entropy(adv_score, torch.ones_like(adv_score))
                lstm_att_reg = torch.mean(torch.var(att_weights, dim=-1))
                
                lstm_total_loss = torch.mean(lstm_recon_loss) + 0.1 * lstm_uncertainty_loss + \
                                 0.05 * lstm_adv_loss + 0.01 * lstm_att_reg
                
                lstm_total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.lstm_gru_model.parameters(), max_norm=1.0)
                opt_lstm.step()
                epoch_losses['lstm'] += lstm_total_loss.item()
                
                # Train VAE model
                opt_vae.zero_grad()
                recon_vae, mu, logvar, z = self.vae_model(flat_data)
                
                vae_recon_loss = F.mse_loss(recon_vae, flat_data)
                vae_kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / flat_data.size(0)
                vae_total_loss = vae_recon_loss + 0.1 * vae_kl_loss
                
                vae_total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.vae_model.parameters(), max_norm=1.0)
                opt_vae.step()
                epoch_losses['vae'] += vae_total_loss.item()
                
                # Train Transformer model
                opt_transformer.zero_grad()
                recon_trans, encoded_trans, bottleneck_trans = self.transformer_model(seq_data)
                
                trans_recon_loss = F.mse_loss(recon_trans, seq_data)
                trans_bottleneck_reg = torch.mean(torch.abs(bottleneck_trans))
                trans_total_loss = trans_recon_loss + 0.01 * trans_bottleneck_reg
                
                trans_total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.transformer_model.parameters(), max_norm=1.0)
                opt_transformer.step()
                epoch_losses['transformer'] += trans_total_loss.item()
                
                # Collect features for post-training
                if epoch >= epochs - 5:  # Last few epochs
                    with torch.no_grad():
                        features = torch.cat([
                            hidden_states.mean(dim=1),
                            z,
                            bottleneck_trans.mean(dim=1)
                        ], dim=1)
                        all_features.append(features.cpu().numpy())
                        
                        # Update memory bank
                        if len(self.memory_bank) < self.memory_size:
                            self.memory_bank.extend(features.cpu().numpy())
                        else:
                            # Replace oldest samples
                            replace_idx = np.random.choice(len(self.memory_bank), size=len(features))
                            for i, idx in enumerate(replace_idx):
                                self.memory_bank[idx] = features[i].cpu().numpy()
            
            # Update schedulers
            sched_lstm.step()
            sched_vae.step()
            sched_transformer.step()
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch+1}/{epochs} - LSTM: {epoch_losses["lstm"]/len(train_loader):.4f}, '
                      f'VAE: {epoch_losses["vae"]/len(train_loader):.4f}, '
                      f'Transformer: {epoch_losses["transformer"]/len(train_loader):.4f}')
        
        # Train GMM on collected features
        if all_features:
            features_array = np.vstack(all_features)
            self.gmm.fit(features_array)
            if verbose:
                print("Trained Gaussian Mixture Model on latent features")
        
        # Convert memory bank to numpy array
        self.memory_bank = np.array(self.memory_bank)
    
    def predict(self, test_loader):
        """Enhanced prediction with multiple models and techniques"""
        all_models = [self.lstm_gru_model, self.vae_model, self.transformer_model]
        for model in all_models:
            model.eval()
        
        scores = []
        labels = []
        
        with torch.no_grad():
            for batch_data, batch_labels in test_loader:
                batch_data = batch_data.to(device)
                seq_data = self._prepare_sequence(batch_data)
                flat_data = self._prepare_flat(batch_data)
                
                # LSTM-GRU scores
                recon_lstm, att_weights, hidden_states, adv_score, uncertainty = self.lstm_gru_model(seq_data)
                lstm_recon_error = torch.mean((seq_data - recon_lstm) ** 2, dim=(1, 2))
                lstm_uncertainty_score = torch.mean(uncertainty, dim=(1, 2))
                lstm_att_score = torch.var(att_weights.mean(dim=1), dim=-1)
                lstm_adv_score = adv_score.squeeze()
                
                # VAE scores
                recon_vae, mu, logvar, z = self.vae_model(flat_data)
                vae_recon_error = torch.mean((flat_data - recon_vae) ** 2, dim=1)
                vae_kl_score = torch.sum(mu**2 + torch.exp(logvar) - logvar - 1, dim=1)
                
                # Transformer scores
                recon_trans, encoded_trans, bottleneck_trans = self.transformer_model(seq_data)
                trans_recon_error = torch.mean((seq_data - recon_trans) ** 2, dim=(1, 2))
                
                # Ensemble features for GMM
                ensemble_features = torch.cat([
                    hidden_states.mean(dim=1),
                    z,
                    bottleneck_trans.mean(dim=1)
                ], dim=1)
                
                # GMM anomaly scores
                gmm_scores = -self.gmm.score_samples(ensemble_features.cpu().numpy())
                
                # Memory-based anomaly scores (distance to nearest normal prototype)
                if len(self.memory_bank) > 0:
                    distances = np.linalg.norm(
                        ensemble_features.cpu().numpy()[:, np.newaxis] - 
                        self.memory_bank[np.newaxis, :], axis=2
                    )
                    memory_scores = np.min(distances, axis=1)
                else:
                    memory_scores = np.zeros(len(ensemble_features))
                
                # Statistical ensemble scoring
                individual_scores = torch.stack([
                    lstm_recon_error,
                    lstm_uncertainty_score,
                    lstm_att_score,
                    lstm_adv_score,
                    vae_recon_error,
                    vae_kl_score,
                    trans_recon_error,
                ], dim=1)
                
                # Adaptive weighting based on score consistency
                score_std = torch.std(individual_scores, dim=1)
                reliability_weights = F.softmax(-score_std, dim=0)
                
                # Weighted ensemble
                weighted_scores = torch.sum(individual_scores * reliability_weights.unsqueeze(1), dim=1)
                
                # Final ensemble combining all methods
                final_scores = (
                    0.3 * torch.mean(individual_scores, dim=1) +  # Average of neural methods
                    0.2 * torch.tensor(gmm_scores, device=device) +  # GMM scores
                    0.2 * torch.tensor(memory_scores, device=device) +  # Memory-based scores  
                    0.3 * weighted_scores  # Adaptively weighted scores
                )
                
                scores.extend(final_scores.cpu().numpy())
                labels.extend(batch_labels.numpy())
        
        return np.array(scores), np.array(labels)

def prepare_data(dataset_name, normal_class, batch_size=64):
    """Prepare dataset with augmentation"""
    if dataset_name == 'MNIST':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomRotation(5),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_data = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform_train)
        test_data = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform_test)
        input_shape = (1, 28, 28)
    elif dataset_name == 'CIFAR10':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        train_data = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
        test_data = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
        input_shape = (3, 32, 32)
    
    train_normal = [(x, 0) for x, y in train_data if y == normal_class]
    test_binary = [(x, 0 if y == normal_class else 1) for x, y in test_data]
    
    train_loader = DataLoader(train_normal, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_binary, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, input_shape

def evaluate_all_classes(dataset_name='MNIST', epochs=35):
    """Evaluate enhanced system on all classes"""
    if dataset_name == 'MNIST':
        num_classes, class_names = 10, [str(i) for i in range(10)]
    else:
        num_classes = 10
        class_names = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    
    print(f"Enhanced Multi-Model Autoencoder Evaluation - {dataset_name}")
    print("=" * 60)
    
    results = {'Class': [], 'Class_Name': [], 'AUC': []}
    
    for normal_class in range(num_classes):
        print(f"\nClass {normal_class} ({class_names[normal_class]}) as normal...")
        
        train_loader, test_loader, input_shape = prepare_data(dataset_name, normal_class)
        
        detector = EnhancedAnomalyDetector(input_shape)
        detector.train(train_loader, epochs=epochs, verbose=False)
        scores, labels = detector.predict(test_loader)
        
        try:
            auc = roc_auc_score(labels, scores)
        except:
            auc = 0.5
        
        results['Class'].append(normal_class)
        results['Class_Name'].append(class_names[normal_class])
        results['AUC'].append(auc)
        
        print(f"AUC: {auc:.4f}")
        
        # Memory cleanup
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return pd.DataFrame(results)

def plot_enhanced_results(results_df, dataset_name):
    """Enhanced visualization"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{dataset_name} - Enhanced Multi-Model Performance', fontsize=16, fontweight='bold')
    
    # Performance bar chart
    colors = ['#FF6B6B' if x < 0.85 else '#4ECDC4' if x < 0.95 else '#45B7D1' for x in results_df['AUC']]
    bars = ax1.bar(results_df['Class_Name'], results_df['AUC'], color=colors, alpha=0.8)
    ax1.set_ylabel('AUC Score')
    ax1.set_title('AUC Performance by Class')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.5, 1.0)
    
    for bar, value in zip(bars, results_df['AUC']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Performance distribution
    ax2.hist(results_df['AUC'], bins=15, color='skyblue', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('AUC Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('AUC Score Distribution')
    ax2.axvline(results_df['AUC'].mean(), color='red', linestyle='--', 
               label=f'Mean: {results_df["AUC"].mean():.3f}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Ranking
    sorted_df = results_df.sort_values('AUC')
    gradient_colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(sorted_df)))
    ax3.barh(sorted_df['Class_Name'], sorted_df['AUC'], color=gradient_colors, alpha=0.8)
    ax3.set_xlabel('AUC Score')
    ax3.set_title('Performance Ranking')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0.5, 1.0)
    
    # Performance categories pie chart
    excellent = sum(results_df['AUC'] >= 0.95)
    very_good = sum((results_df['AUC'] >= 0.9) & (results_df['AUC'] < 0.95))
    good = sum((results_df['AUC'] >= 0.85) & (results_df['AUC'] < 0.9))
    fair = sum(results_df['AUC'] < 0.85)
    
    categories = ['Excellent\n(≥0.95)', 'Very Good\n(0.9-0.95)', 'Good\n(0.85-0.9)', 'Needs Work\n(<0.85)']
    sizes = [excellent, very_good, good, fair]
    colors_pie = ['#2ECC71', '#3498DB', '#F39C12', '#E74C3C']
    
    wedges, texts, autotexts = ax4.pie(sizes, labels=categories, colors=colors_pie, autopct='%1.0f',
                                      startangle=90, textprops={'fontsize': 10})
    ax4.set_title('Performance Categories')
    
    plt.tight_layout()
    plt.show()

def print_enhanced_summary(results_df, dataset_name):
    """Enhanced results summary"""
    print(f"\n{'='*70}")
    print(f"ENHANCED MULTI-MODEL RESULTS - {dataset_name}")
    print(f"{'='*70}")
    
    sorted_df = results_df.sort_values('AUC', ascending=False)
    print(sorted_df.to_string(index=False))
    
    mean_auc = results_df['AUC'].mean()
    best_class = sorted_df.iloc[0]['Class_Name']
    worst_class = sorted_df.iloc[-1]['Class_Name']
    
    print(f"\nAverage AUC: {mean_auc:.4f}")
    print(f"Best Performing Class: {best_class}")
    print(f"Worst Performing Class: {worst_class}")
    print(f"{'='*70}\n")

# ================= Example Run ================
if __name__ == "__main__":
    # Example for MNIST
    results_df = evaluate_all_classes(dataset_name='MNIST', epochs=10)  # reduce epochs for quick test
    print_enhanced_summary(results_df, 'MNIST')
    plot_enhanced_results(results_df, 'MNIST')
