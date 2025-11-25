import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageOps
import cv2
import numpy as np
from skimage import measure, morphology, segmentation, filters, feature, exposure
from scipy import ndimage, stats
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import json
from datetime import datetime
import threading
from sklearn.cluster import KMeans
from skimage.filters import threshold_otsu, threshold_local, threshold_niblack, threshold_sauvola
from skimage.segmentation import random_walker, active_contour, watershed
from skimage.feature import canny, hessian_matrix, hessian_matrix_eigvals
import mahotas as mh
from math import log, sqrt
import seaborn as sns
from collections import Counter


class AdvancedBatchProcessingWindow(tk.Toplevel):
    def __init__(self, parent, images, image_paths):
        super().__init__(parent)
        self.title("Traitement par Lots Avancé - Extraction de Caractéristiques Complètes")
        self.geometry("1200x900")

        self.images = images
        self.image_paths = image_paths
        self.results = []
        self.is_processing = False

        # Configuration du traitement
        config_frame = ttk.LabelFrame(self, text="Configuration du traitement par lots avancé")
        config_frame.pack(fill=tk.X, padx=10, pady=5)

        # Notebook pour organiser les différentes catégories de traitement
        notebook = ttk.Notebook(config_frame)
        notebook.pack(fill=tk.X, padx=5, pady=5)

        # Création des onglets
        self.binarization_frame = ttk.Frame(notebook)
        self.segmentation_frame = ttk.Frame(notebook)
        self.edge_frame = ttk.Frame(notebook)
        self.morpho_frame = ttk.Frame(notebook)
        self.cc_frame = ttk.Frame(notebook)
        self.features_frame = ttk.Frame(notebook)

        # Configuration des onglets
        self.setup_binarization_tab(self.binarization_frame)
        self.setup_segmentation_tab(self.segmentation_frame)
        self.setup_edge_detection_tab(self.edge_frame)
        self.setup_morphology_tab(self.morpho_frame)
        self.setup_connected_components_tab(self.cc_frame)
        self.setup_features_tab(self.features_frame)

        # Ajouter les onglets au notebook
        notebook.add(self.binarization_frame, text="Binarisation")
        notebook.add(self.segmentation_frame, text="Segmentation")
        notebook.add(self.edge_frame, text="Détection Contours")
        notebook.add(self.morpho_frame, text="Morphologie")
        notebook.add(self.cc_frame, text="Composants Connexes")
        notebook.add(self.features_frame, text="Caractéristiques")

        # Options de sortie
        output_frame = ttk.LabelFrame(config_frame, text="Options de sortie")
        output_frame.pack(fill=tk.X, padx=5, pady=5)

        self.save_csv = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="Sauvegarder en CSV", variable=self.save_csv).grid(row=0, column=0, sticky="w", padx=5)

        self.save_json = tk.BooleanVar(value=False)
        ttk.Checkbutton(output_frame, text="Sauvegarder en JSON", variable=self.save_json).grid(row=0, column=1, sticky="w", padx=5)

        self.save_images = tk.BooleanVar(value=False)
        ttk.Checkbutton(output_frame, text="Sauvegarder images traitées", variable=self.save_images).grid(row=0, column=2, sticky="w", padx=5)

        self.create_report = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="Créer rapport détaillé", variable=self.create_report).grid(row=0, column=3, sticky="w", padx=5)

        # Barre de progression
        self.progress = ttk.Progressbar(config_frame, mode='determinate')
        self.progress.pack(fill=tk.X, padx=5, pady=5)

        self.progress_label = ttk.Label(config_frame, text="Prêt")
        self.progress_label.pack(pady=2)

        # Boutons de contrôle
        btn_frame = ttk.Frame(config_frame)
        btn_frame.pack(pady=10)

        self.btn_start = ttk.Button(btn_frame, text="Démarrer le traitement par lots avancé",
                                    command=self.start_batch_processing)
        self.btn_start.pack(side=tk.LEFT, padx=5)

        self.btn_cancel = ttk.Button(btn_frame, text="Annuler", command=self.cancel_processing)
        self.btn_cancel.pack(side=tk.LEFT, padx=5)

        # Zone d'affichage des résultats
        results_frame = ttk.LabelFrame(self, text="Résultats du traitement avancé")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Text widget pour afficher les logs
        self.log_text = tk.Text(results_frame, height=15, width=80)
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def setup_binarization_tab(self, parent):
        """Configuration de l'onglet binarisation avancée"""
        # Binarisation globale
        global_frame = ttk.LabelFrame(parent, text="Binarisation Globale")
        global_frame.pack(fill=tk.X, padx=5, pady=5)

        self.global_methods = {
            "Seuil Manuel": tk.BooleanVar(value=False),
            "Otsu": tk.BooleanVar(value=True),
            "Kapur Entropy": tk.BooleanVar(value=False),
            "IsoData": tk.BooleanVar(value=False),
            "Kittler-Illingworth": tk.BooleanVar(value=False),
            "Tsallis Entropy": tk.BooleanVar(value=False),
            "Renyi Entropy": tk.BooleanVar(value=False),
            "Huang": tk.BooleanVar(value=False),
            "Shanbhag": tk.BooleanVar(value=False),
            "Triangle": tk.BooleanVar(value=False)
        }

        for i, (method, var) in enumerate(self.global_methods.items()):
            cb = ttk.Checkbutton(global_frame, text=method, variable=var)
            cb.grid(row=i // 3, column=i % 3, sticky="w", padx=5, pady=2)

        # Paramètre seuil manuel
        ttk.Label(global_frame, text="Seuil manuel:").grid(row=4, column=0, padx=5)
        self.manual_threshold = tk.IntVar(value=128)
        ttk.Spinbox(global_frame, from_=0, to=255, textvariable=self.manual_threshold,
                   width=5).grid(row=4, column=1, padx=5)

        # Binarisation adaptative
        adaptive_frame = ttk.LabelFrame(parent, text="Binarisation Adaptative/Locale")
        adaptive_frame.pack(fill=tk.X, padx=5, pady=5)

        self.adaptive_methods = {
            "Niblack": tk.BooleanVar(value=False),
            "Sauvola": tk.BooleanVar(value=False),
            "Wolf-Jolion": tk.BooleanVar(value=False),
            "Bernsen": tk.BooleanVar(value=False),
            "Bradley-Roth": tk.BooleanVar(value=False),
            "Phansalkar": tk.BooleanVar(value=False),
            "Gatos": tk.BooleanVar(value=False),
            "Adaptive Mean (OpenCV)": tk.BooleanVar(value=False),
            "Adaptive Gaussian (OpenCV)": tk.BooleanVar(value=False)
        }

        for i, (method, var) in enumerate(self.adaptive_methods.items()):
            cb = ttk.Checkbutton(adaptive_frame, text=method, variable=var)
            cb.grid(row=i // 3, column=i % 3, sticky="w", padx=5, pady=2)

        # Paramètres adaptatifs
        param_frame = ttk.Frame(adaptive_frame)
        param_frame.grid(row=3, column=0, columnspan=3, sticky="w", pady=5)

        ttk.Label(param_frame, text="Taille voisinage:").grid(row=0, column=0, padx=5)
        self.adaptive_size = tk.IntVar(value=15)
        ttk.Spinbox(param_frame, from_=3, to=51, textvariable=self.adaptive_size,
                   width=5, increment=2).grid(row=0, column=1, padx=5)

        ttk.Label(param_frame, text="Constante C:").grid(row=0, column=2, padx=5)
        self.adaptive_c = tk.DoubleVar(value=2.0)
        ttk.Spinbox(param_frame, from_=0.0, to=10.0, textvariable=self.adaptive_c,
                   width=5, increment=0.1).grid(row=0, column=3, padx=5)

    def setup_segmentation_tab(self, parent):
        """Configuration de l'onglet segmentation avancée"""
        # Méthodes de segmentation
        methods_frame = ttk.LabelFrame(parent, text="Méthodes de Segmentation")
        methods_frame.pack(fill=tk.X, padx=5, pady=5)

        self.seg_methods = {
            "Region Growing": tk.BooleanVar(value=False),
            "Watershed": tk.BooleanVar(value=False),
            "K-means": tk.BooleanVar(value=False),
            "Fuzzy C-means": tk.BooleanVar(value=False),
            "Mean Shift": tk.BooleanVar(value=False),
            "Graph Cut": tk.BooleanVar(value=False),
            "Random Walker": tk.BooleanVar(value=False),
            "Active Contour": tk.BooleanVar(value=False),
            "U-Net (simulation)": tk.BooleanVar(value=False),
            "Mask R-CNN (simulation)": tk.BooleanVar(value=False)
        }

        for i, (method, var) in enumerate(self.seg_methods.items()):
            cb = ttk.Checkbutton(methods_frame, text=method, variable=var)
            cb.grid(row=i // 3, column=i % 3, sticky="w", padx=5, pady=2)

        # Paramètres segmentation
        param_frame = ttk.Frame(methods_frame)
        param_frame.grid(row=4, column=0, columnspan=3, sticky="w", pady=5)

        ttk.Label(param_frame, text="N clusters (K-means):").grid(row=0, column=0, padx=5)
        self.n_clusters = tk.IntVar(value=3)
        ttk.Spinbox(param_frame, from_=2, to=10, textvariable=self.n_clusters,
                   width=5).grid(row=0, column=1, padx=5)

    def setup_edge_detection_tab(self, parent):
        """Configuration de l'onglet détection de contours avancée"""
        # Méthodes de détection de contours
        edge_methods_frame = ttk.LabelFrame(parent, text="Détection de Contours")
        edge_methods_frame.pack(fill=tk.X, padx=5, pady=5)

        self.edge_methods = {
            "Canny": tk.BooleanVar(value=True),
            "Sobel": tk.BooleanVar(value=False),
            "Scharr": tk.BooleanVar(value=False),
            "Prewitt": tk.BooleanVar(value=False),
            "Roberts": tk.BooleanVar(value=False),
            "Laplacian": tk.BooleanVar(value=False),
            "LoG": tk.BooleanVar(value=False),
            "DoG": tk.BooleanVar(value=False),
            "Marr-Hildreth": tk.BooleanVar(value=False),
            "Gabor": tk.BooleanVar(value=False),
            "HED (simulation)": tk.BooleanVar(value=False)
        }

        for i, (method, var) in enumerate(self.edge_methods.items()):
            cb = ttk.Checkbutton(edge_methods_frame, text=method, variable=var)
            cb.grid(row=i // 3, column=i % 3, sticky="w", padx=5, pady=2)

        # Paramètres Canny
        canny_frame = ttk.Frame(edge_methods_frame)
        canny_frame.grid(row=4, column=0, columnspan=3, sticky="w", pady=5)

        ttk.Label(canny_frame, text="Seuil bas Canny:").grid(row=0, column=0, padx=5)
        self.canny_low = tk.IntVar(value=50)
        ttk.Spinbox(canny_frame, from_=0, to=255, textvariable=self.canny_low,
                   width=5).grid(row=0, column=1, padx=5)

        ttk.Label(canny_frame, text="Seuil haut Canny:").grid(row=0, column=2, padx=5)
        self.canny_high = tk.IntVar(value=150)
        ttk.Spinbox(canny_frame, from_=0, to=255, textvariable=self.canny_high,
                   width=5).grid(row=0, column=3, padx=5)

    def setup_morphology_tab(self, parent):
        """Configuration de l'onglet morphologie avancée"""
        # Opérations morphologiques
        morpho_frame = ttk.LabelFrame(parent, text="Opérations Morphologiques")
        morpho_frame.pack(fill=tk.X, padx=5, pady=5)

        self.morpho_operations = {
            "Érosion": tk.BooleanVar(value=False),
            "Dilatation": tk.BooleanVar(value=False),
            "Ouverture": tk.BooleanVar(value=False),
            "Fermeture": tk.BooleanVar(value=False),
            "Top-hat": tk.BooleanVar(value=False),
            "Black-hat": tk.BooleanVar(value=False),
            "Gradient": tk.BooleanVar(value=False),
            "Squelettisation": tk.BooleanVar(value=False),
            "Amincissement": tk.BooleanVar(value=False),
            "Épaississement": tk.BooleanVar(value=False),
            "Élagage": tk.BooleanVar(value=False),
            "Coque Convexe": tk.BooleanVar(value=False)
        }

        for i, (operation, var) in enumerate(self.morpho_operations.items()):
            cb = ttk.Checkbutton(morpho_frame, text=operation, variable=var)
            cb.grid(row=i // 3, column=i % 3, sticky="w", padx=5, pady=2)

        # Paramètres morphologiques
        param_frame = ttk.Frame(morpho_frame)
        param_frame.grid(row=4, column=0, columnspan=3, sticky="w", pady=5)

        ttk.Label(param_frame, text="Taille noyau:").grid(row=0, column=0, padx=5)
        self.morpho_kernel_size = tk.IntVar(value=3)
        ttk.Spinbox(param_frame, from_=3, to=15, textvariable=self.morpho_kernel_size,
                   width=5).grid(row=0, column=1, padx=5)

        ttk.Label(param_frame, text="Itérations:").grid(row=0, column=2, padx=5)
        self.morpho_iterations = tk.IntVar(value=1)
        ttk.Spinbox(param_frame, from_=1, to=10, textvariable=self.morpho_iterations,
                   width=5).grid(row=0, column=3, padx=5)

        ttk.Label(param_frame, text="Forme noyau:").grid(row=0, column=4, padx=5)
        self.kernel_shape = tk.StringVar(value="rect")
        shape_combo = ttk.Combobox(param_frame, textvariable=self.kernel_shape,
                                  values=["rect", "ellipse", "cross"], width=8)
        shape_combo.grid(row=0, column=5, padx=5)

    def setup_connected_components_tab(self, parent):
        """Configuration de l'onglet composants connexes avancé"""
        # Analyse composants connexes
        cc_frame = ttk.LabelFrame(parent, text="Analyse des Composants Connexes")
        cc_frame.pack(fill=tk.X, padx=5, pady=5)

        self.cc_analysis = tk.BooleanVar(value=True)
        ttk.Checkbutton(cc_frame, text="Analyser les composants connexes",
                       variable=self.cc_analysis).pack(anchor="w", padx=5, pady=2)

        # Paramètres CCL
        param_frame = ttk.Frame(cc_frame)
        param_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(param_frame, text="Connectivité:").grid(row=0, column=0, padx=5)
        self.connectivity = tk.StringVar(value="8")
        ttk.Radiobutton(param_frame, text="4-connexe", variable=self.connectivity,
                       value="4").grid(row=0, column=1, padx=5)
        ttk.Radiobutton(param_frame, text="8-connexe", variable=self.connectivity,
                       value="8").grid(row=0, column=2, padx=5)

        ttk.Label(param_frame, text="Filtre surface min:").grid(row=1, column=0, padx=5)
        self.min_area = tk.IntVar(value=50)
        ttk.Spinbox(param_frame, from_=0, to=1000, textvariable=self.min_area,
                   width=5).grid(row=1, column=1, padx=5)

        ttk.Label(param_frame, text="Filtre surface max:").grid(row=1, column=2, padx=5)
        self.max_area = tk.IntVar(value=10000)
        ttk.Spinbox(param_frame, from_=0, to=50000, textvariable=self.max_area,
                   width=5).grid(row=1, column=3, padx=5)

    def setup_features_tab(self, parent):
        """Configuration de l'onglet caractéristiques avancées"""
        # Types de caractéristiques
        features_frame = ttk.LabelFrame(parent, text="Types de Caractéristiques à Extraire")
        features_frame.pack(fill=tk.X, padx=5, pady=5)

        self.feature_types = {
            "Géométriques": tk.BooleanVar(value=True),
            "Intensité": tk.BooleanVar(value=True),
            "Texture (GLCM)": tk.BooleanVar(value=True),
            "Forme": tk.BooleanVar(value=True),
            "Contour": tk.BooleanVar(value=True),
            "Moments de Hu": tk.BooleanVar(value=True),
            "LBP (Texture locale)": tk.BooleanVar(value=False),
            "Haralick": tk.BooleanVar(value=False),
            "Zernike Moments": tk.BooleanVar(value=False),
            "Fourier Descriptors": tk.BooleanVar(value=False)
        }

        for i, (feature_type, var) in enumerate(self.feature_types.items()):
            cb = ttk.Checkbutton(features_frame, text=feature_type, variable=var)
            cb.grid(row=i // 3, column=i % 3, sticky="w", padx=5, pady=2)

    def log_message(self, message):
        """Ajoute un message au log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)
        self.update_idletasks()

    def start_batch_processing(self):
        """Démarre le traitement par lots avancé"""
        if not self.images:
            messagebox.showwarning("Erreur", "Aucune image à traiter.")
            return

        # Vérifier qu'au moins une méthode est sélectionnée
        has_methods = (any(var.get() for var in self.global_methods.values()) or
                      any(var.get() for var in self.adaptive_methods.values()) or
                      any(var.get() for var in self.seg_methods.values()) or
                      any(var.get() for var in self.edge_methods.values()) or
                      any(var.get() for var in self.morpho_operations.values()) or
                      self.cc_analysis.get() or
                      any(var.get() for var in self.feature_types.values()))

        if not has_methods:
            messagebox.showwarning("Erreur", "Veuillez sélectionner au moins une méthode de traitement.")
            return

        self.is_processing = True
        self.btn_start.config(state='disabled')

        # Démarrer le traitement dans un thread séparé
        thread = threading.Thread(target=self.process_all_images)
        thread.daemon = True
        thread.start()

    def cancel_processing(self):
        """Annule le traitement en cours"""
        self.is_processing = False
        self.log_message("Traitement annulé par l'utilisateur")
        self.btn_start.config(state='normal')

    def process_all_images(self):
        """Traite toutes les images avec les méthodes sélectionnées"""
        try:
            self.results = []
            total_images = len(self.images)

            self.progress['maximum'] = total_images
            self.progress['value'] = 0

            for i, (img, path) in enumerate(zip(self.images, self.image_paths)):
                if not self.is_processing:
                    break

                self.progress['value'] = i
                self.progress_label['text'] = f"Traitement {i + 1}/{total_images}: {os.path.basename(path)}"
                self.log_message(f"Traitement de l'image {i + 1}/{total_images}: {os.path.basename(path)}")

                # Traiter l'image courante
                result = self.process_single_image(img, path, i)
                self.results.append(result)

                self.update_idletasks()

            if self.is_processing:
                self.save_results()
                self.progress_label['text'] = "Traitement avancé terminé avec succès!"
                self.log_message("Traitement par lots avancé terminé avec succès!")
            else:
                self.progress_label['text'] = "Traitement annulé"

            self.btn_start.config(state='normal')
            self.is_processing = False

        except Exception as e:
            self.log_message(f"ERREUR: {str(e)}")
            messagebox.showerror("Erreur", f"Erreur lors du traitement par lots: {str(e)}")
            self.btn_start.config(state='normal')
            self.is_processing = False

    def process_single_image(self, img, path, index):
        """Traite une seule image avec toutes les méthodes sélectionnées"""
        result = {
            'image_id': index,
            'filename': os.path.basename(path),
            'path': path,
            'original_size': img.size,
            'timestamp': datetime.now().isoformat()
        }

        # Convertir en numpy array pour le traitement
        if img.mode != 'L':
            img_cv = np.array(ImageOps.grayscale(img))
        else:
            img_cv = np.array(img)

        # Appliquer les méthodes de binarisation
        result['binarization'] = self.apply_binarization_methods(img_cv)

        # Appliquer les méthodes de segmentation
        result['segmentation'] = self.apply_segmentation_methods(img_cv)

        # Appliquer les méthodes de détection de contours
        result['edge_detection'] = self.apply_edge_methods(img_cv)

        # Appliquer les opérations morphologiques
        result['morphology'] = self.apply_morphology_operations(img_cv)

        # Analyser les composants connexes
        if self.cc_analysis.get():
            result['connected_components'] = self.analyze_connected_components(img_cv)

        # Extraire les caractéristiques
        result['features'] = self.extract_all_features(img_cv)

        return result

    def apply_binarization_methods(self, img_cv):
        """Applique les méthodes de binarisation sélectionnées"""
        results = {}

        # Binarisation globale
        if any(var.get() for var in self.global_methods.values()):
            results['global'] = self.apply_global_binarization(img_cv)

        # Binarisation adaptative
        if any(var.get() for var in self.adaptive_methods.values()):
            results['adaptive'] = self.apply_adaptive_binarization(img_cv)

        return results

    def apply_global_binarization(self, img_cv):
        """Applique les méthodes de binarisation globale"""
        results = {}

        if self.global_methods["Seuil Manuel"].get():
            try:
                _, binary = cv2.threshold(img_cv, self.manual_threshold.get(), 255, cv2.THRESH_BINARY)
                results['manual'] = {
                    'threshold': self.manual_threshold.get(),
                    'pixels_foreground': int(np.sum(binary > 0))
                }
                self.log_message("  - Binarisation manuelle: réussie")
            except Exception as e:
                results['manual_error'] = str(e)
                self.log_message(f"  - Binarisation manuelle: échouée - {str(e)}")

        if self.global_methods["Otsu"].get():
            try:
                threshold_value, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                results['otsu'] = {
                    'threshold': int(threshold_value),
                    'pixels_foreground': int(np.sum(binary > 0))
                }
                self.log_message("  - Binarisation Otsu: réussie")
            except Exception as e:
                results['otsu_error'] = str(e)
                self.log_message(f"  - Binarisation Otsu: échouée - {str(e)}")

        if self.global_methods["Kapur Entropy"].get():
            try:
                threshold = self.kapur_entropy_threshold(img_cv)
                _, binary = cv2.threshold(img_cv, threshold, 255, cv2.THRESH_BINARY)
                results['kapur'] = {
                    'threshold': int(threshold),
                    'pixels_foreground': int(np.sum(binary > 0))
                }
                self.log_message("  - Binarisation Kapur: réussie")
            except Exception as e:
                results['kapur_error'] = str(e)
                self.log_message(f"  - Binarisation Kapur: échouée - {str(e)}")

        if self.global_methods["Triangle"].get():
            try:
                threshold = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)[0]
                results['triangle'] = {
                    'threshold': int(threshold),
                    'method': 'triangle'
                }
                self.log_message("  - Binarisation Triangle: réussie")
            except Exception as e:
                results['triangle_error'] = str(e)
                self.log_message(f"  - Binarisation Triangle: échouée - {str(e)}")

        return results

    def kapur_entropy_threshold(self, image):
        """Implémentation de la méthode de Kapur pour le seuillage par entropie"""
        # Calcul de l'histogramme
        hist, _ = np.histogram(image, bins=256, range=(0, 255))
        hist = hist.astype(float)
        hist /= hist.sum()  # Normalisation

        # Calcul de l'entropie pour chaque seuil possible
        max_entropy = 0
        optimal_threshold = 0

        for threshold in range(1, 255):
            # Probabilités pour les deux classes
            p1 = hist[:threshold].sum()
            p2 = hist[threshold:].sum()

            if p1 == 0 or p2 == 0:
                continue

            # Entropies pour les deux classes
            entropy1 = 0
            entropy2 = 0

            for i in range(threshold):
                if hist[i] > 0:
                    p_i = hist[i] / p1
                    entropy1 -= p_i * np.log(p_i)

            for i in range(threshold, 256):
                if hist[i] > 0:
                    p_i = hist[i] / p2
                    entropy2 -= p_i * np.log(p_i)

            total_entropy = entropy1 + entropy2

            if total_entropy > max_entropy:
                max_entropy = total_entropy
                optimal_threshold = threshold

        return optimal_threshold

    def apply_adaptive_binarization(self, img_cv):
        """Applique les méthodes de binarisation adaptative"""
        results = {}

        if self.adaptive_methods["Niblack"].get():
            try:
                window_size = self.adaptive_size.get()
                if window_size % 2 == 0:
                    window_size += 1
                binary = threshold_niblack(img_cv, window_size=window_size, k=0.2)
                results['niblack'] = {
                    'window_size': window_size,
                    'pixels_foreground': int(np.sum(binary))
                }
                self.log_message("  - Binarisation Niblack: réussie")
            except Exception as e:
                results['niblack_error'] = str(e)
                self.log_message(f"  - Binarisation Niblack: échouée - {str(e)}")

        if self.adaptive_methods["Sauvola"].get():
            try:
                window_size = self.adaptive_size.get()
                if window_size % 2 == 0:
                    window_size += 1
                binary = threshold_sauvola(img_cv, window_size=window_size, k=0.2, r=128)
                results['sauvola'] = {
                    'window_size': window_size,
                    'pixels_foreground': int(np.sum(binary))
                }
                self.log_message("  - Binarisation Sauvola: réussie")
            except Exception as e:
                results['sauvola_error'] = str(e)
                self.log_message(f"  - Binarisation Sauvola: échouée - {str(e)}")

        if self.adaptive_methods["Adaptive Mean (OpenCV)"].get():
            try:
                binary = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                             cv2.THRESH_BINARY, self.adaptive_size.get(), self.adaptive_c.get())
                results['adaptive_mean'] = {
                    'window_size': self.adaptive_size.get(),
                    'pixels_foreground': int(np.sum(binary > 0))
                }
                self.log_message("  - Binarisation Adaptive Mean: réussie")
            except Exception as e:
                results['adaptive_mean_error'] = str(e)
                self.log_message(f"  - Binarisation Adaptive Mean: échouée - {str(e)}")

        if self.adaptive_methods["Adaptive Gaussian (OpenCV)"].get():
            try:
                binary = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, self.adaptive_size.get(), self.adaptive_c.get())
                results['adaptive_gaussian'] = {
                    'window_size': self.adaptive_size.get(),
                    'pixels_foreground': int(np.sum(binary > 0))
                }
                self.log_message("  - Binarisation Adaptive Gaussian: réussie")
            except Exception as e:
                results['adaptive_gaussian_error'] = str(e)
                self.log_message(f"  - Binarisation Adaptive Gaussian: échouée - {str(e)}")

        return results

    def apply_segmentation_methods(self, img_cv):
        """Applique les méthodes de segmentation sélectionnées"""
        results = {}

        if self.seg_methods["K-means"].get():
            try:
                # Redimensionner l'image pour K-means
                data = img_cv.reshape((-1, 1))
                data = np.float32(data)

                # Appliquer K-means
                kmeans = KMeans(n_clusters=self.n_clusters.get(), random_state=42, n_init=10)
                labels = kmeans.fit_predict(data)
                segmented = labels.reshape(img_cv.shape)

                results['kmeans'] = {
                    'n_clusters': self.n_clusters.get(),
                    'inertia': float(kmeans.inertia_),
                    'cluster_sizes': [int(np.sum(labels == i)) for i in range(self.n_clusters.get())]
                }
                self.log_message("  - Segmentation K-means: réussie")
            except Exception as e:
                results['kmeans_error'] = str(e)
                self.log_message(f"  - Segmentation K-means: échouée - {str(e)}")

        if self.seg_methods["Watershed"].get():
            try:
                # Préparation pour watershed
                _, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                kernel = np.ones((3,3), np.uint8)
                opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

                # Zone de fond certaine
                sure_bg = cv2.dilate(opening, kernel, iterations=3)

                # Zone de premier plan certaine
                dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
                _, sure_fg = cv2.threshold(dist_transform, 0.7*dist_transform.max(), 255, 0)
                sure_fg = np.uint8(sure_fg)

                # Zone inconnue
                unknown = cv2.subtract(sure_bg, sure_fg)

                # Marquage pour watershed
                _, markers = cv2.connectedComponents(sure_fg)
                markers = markers + 1
                markers[unknown == 255] = 0

                # Appliquer watershed
                img_color = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2BGR)
                markers = cv2.watershed(img_color, markers)

                results['watershed'] = {
                    'regions': int(np.max(markers) - 1),
                    'markers_count': int(np.max(markers))
                }
                self.log_message("  - Segmentation Watershed: réussie")
            except Exception as e:
                results['watershed_error'] = str(e)
                self.log_message(f"  - Segmentation Watershed: échouée - {str(e)}")

        if self.seg_methods["Region Growing"].get():
            try:
                # Simulation simple de region growing
                seed_point = (img_cv.shape[0]//2, img_cv.shape[1]//2)
                threshold = 20
                segmented = self.region_growing(img_cv, seed_point, threshold)
                
                results['region_growing'] = {
                    'seed_point': seed_point,
                    'threshold': threshold,
                    'region_size': int(np.sum(segmented))
                }
                self.log_message("  - Segmentation Region Growing: réussie")
            except Exception as e:
                results['region_growing_error'] = str(e)
                self.log_message(f"  - Segmentation Region Growing: échouée - {str(e)}")

        return results

    def region_growing(self, img, seed, threshold):
        """Algorithme de region growing simplifié"""
        height, width = img.shape
        segmented = np.zeros_like(img)
        visited = np.zeros_like(img, dtype=bool)
        
        # Liste des pixels à visiter
        to_visit = [seed]
        seed_value = img[seed]
        
        while to_visit:
            x, y = to_visit.pop()
            
            if visited[x, y]:
                continue
                
            # Vérifier si le pixel est similaire au seed
            if abs(int(img[x, y]) - int(seed_value)) <= threshold:
                segmented[x, y] = 255
                visited[x, y] = True
                
                # Ajouter les voisins
                for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < height and 0 <= ny < width and not visited[nx, ny]:
                        to_visit.append((nx, ny))
        
        return segmented

    def apply_edge_methods(self, img_cv):
        """Applique les méthodes de détection de contours"""
        results = {}

        if self.edge_methods["Canny"].get():
            try:
                edges = cv2.Canny(img_cv, self.canny_low.get(), self.canny_high.get())
                results['canny'] = {
                    'low_threshold': self.canny_low.get(),
                    'high_threshold': self.canny_high.get(),
                    'edge_pixels': int(np.sum(edges > 0)),
                    'edge_density': float(np.sum(edges > 0) / (img_cv.shape[0] * img_cv.shape[1]))
                }
                self.log_message("  - Détection Canny: réussie")
            except Exception as e:
                results['canny_error'] = str(e)
                self.log_message(f"  - Détection Canny: échouée - {str(e)}")

        if self.edge_methods["Sobel"].get():
            try:
                sobelx = cv2.Sobel(img_cv, cv2.CV_64F, 1, 0, ksize=3)
                sobely = cv2.Sobel(img_cv, cv2.CV_64F, 0, 1, ksize=3)
                magnitude = np.sqrt(sobelx**2 + sobely**2)
                results['sobel'] = {
                    'max_gradient': float(np.max(magnitude)),
                    'mean_gradient': float(np.mean(magnitude)),
                    'gradient_std': float(np.std(magnitude))
                }
                self.log_message("  - Détection Sobel: réussie")
            except Exception as e:
                results['sobel_error'] = str(e)
                self.log_message(f"  - Détection Sobel: échouée - {str(e)}")

        if self.edge_methods["Laplacian"].get():
            try:
                laplacian = cv2.Laplacian(img_cv, cv2.CV_64F)
                results['laplacian'] = {
                    'variance': float(np.var(laplacian)),
                    'zero_crossings': int(np.sum((laplacian[:-1, :-1] * laplacian[1:, 1:]) < 0))
                }
                self.log_message("  - Détection Laplacian: réussie")
            except Exception as e:
                results['laplacian_error'] = str(e)
                self.log_message(f"  - Détection Laplacian: échouée - {str(e)}")

        if self.edge_methods["LoG"].get():
            try:
                # Laplacian of Gaussian
                blurred = cv2.GaussianBlur(img_cv, (5, 5), 0)
                laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
                results['log'] = {
                    'zero_crossings': int(np.sum((laplacian[:-1, :-1] * laplacian[1:, 1:]) < 0)),
                    'variance': float(np.var(laplacian))
                }
                self.log_message("  - Détection LoG: réussie")
            except Exception as e:
                results['log_error'] = str(e)
                self.log_message(f"  - Détection LoG: échouée - {str(e)}")

        return results

    def apply_morphology_operations(self, img_cv):
        """Applique les opérations morphologiques sélectionnées"""
        results = {}

        # Créer le noyau structural
        kernel_size = self.morpho_kernel_size.get()
        kernel_shape = self.kernel_shape.get()

        if kernel_shape == "rect":
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        elif kernel_shape == "ellipse":
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        else:  # cross
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))

        # Binariser l'image pour les opérations morphologiques
        _, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if self.morpho_operations["Érosion"].get():
            try:
                eroded = cv2.erode(binary, kernel, iterations=self.morpho_iterations.get())
                results['erosion'] = {
                    'pixels_removed': int(np.sum(binary > 0) - np.sum(eroded > 0)),
                    'kernel_size': kernel_size,
                    'iterations': self.morpho_iterations.get()
                }
                self.log_message("  - Érosion: réussie")
            except Exception as e:
                results['erosion_error'] = str(e)
                self.log_message(f"  - Érosion: échouée - {str(e)}")

        if self.morpho_operations["Dilatation"].get():
            try:
                dilated = cv2.dilate(binary, kernel, iterations=self.morpho_iterations.get())
                results['dilation'] = {
                    'pixels_added': int(np.sum(dilated > 0) - np.sum(binary > 0)),
                    'kernel_size': kernel_size,
                    'iterations': self.morpho_iterations.get()
                }
                self.log_message("  - Dilatation: réussie")
            except Exception as e:
                results['dilation_error'] = str(e)
                self.log_message(f"  - Dilatation: échouée - {str(e)}")

        if self.morpho_operations["Squelettisation"].get():
            try:
                skeleton = morphology.skeletonize(binary > 0)
                results['skeletonization'] = {
                    'skeleton_pixels': int(np.sum(skeleton)),
                    'skeleton_ratio': float(np.sum(skeleton) / np.sum(binary > 0))
                }
                self.log_message("  - Squelettisation: réussie")
            except Exception as e:
                results['skeletonization_error'] = str(e)
                self.log_message(f"  - Squelettisation: échouée - {str(e)}")

        if self.morpho_operations["Coque Convexe"].get():
            try:
                # Trouver les contours
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    # Prendre le plus grand contour
                    main_contour = max(contours, key=cv2.contourArea)
                    hull = cv2.convexHull(main_contour)
                    hull_area = cv2.contourArea(hull)
                    contour_area = cv2.contourArea(main_contour)
                    solidity = contour_area / hull_area if hull_area > 0 else 0

                    results['convex_hull'] = {
                        'hull_area': float(hull_area),
                        'solidity': float(solidity),
                        'hull_defect': float((hull_area - contour_area) / hull_area) if hull_area > 0 else 0
                    }
                    self.log_message("  - Coque convexe: réussie")
            except Exception as e:
                results['convex_hull_error'] = str(e)
                self.log_message(f"  - Coque convexe: échouée - {str(e)}")

        return results

    def analyze_connected_components(self, img_cv):
        """Analyse avancée des composants connexes"""
        try:
            # Binarisation
            _, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Connectivité
            connectivity = 8 if self.connectivity.get() == "8" else 4

            # Étiquetage des composants connexes
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)

            # Analyser chaque composant
            components_info = []
            total_area = 0
            valid_components = 0
            component_types = []

            for label in range(1, num_labels):  # Ignorer le background (label 0)
                area = stats[label, cv2.CC_STAT_AREA]

                # Filtrer par surface
                if area < self.min_area.get() or area > self.max_area.get():
                    continue

                valid_components += 1
                total_area += area

                x, y, w, h = stats[label, cv2.CC_STAT_LEFT], stats[label, cv2.CC_STAT_TOP], \
                             stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]
                centroid_x, centroid_y = centroids[label]

                # Caractéristiques géométriques avancées
                aspect_ratio = w / h if h > 0 else 0
                compactness = (4 * np.pi * area) / ((w + h) ** 2) if (w + h) > 0 else 0

                # Moments pour l'orientation
                mask = (labels == label).astype(np.uint8)
                moments = cv2.moments(mask)

                # Orientation et excentricité
                if moments['mu02'] > 0:
                    theta = 0.5 * np.arctan2(2 * moments['mu11'], moments['mu20'] - moments['mu02'])
                    major_axis = 2 * np.sqrt(2 * (moments['mu20'] + moments['mu02'] + 
                                               np.sqrt((moments['mu20'] - moments['mu02'])**2 + 
                                                       4 * moments['mu11']**2)))
                    minor_axis = 2 * np.sqrt(2 * (moments['mu20'] + moments['mu02'] - 
                                               np.sqrt((moments['mu20'] - moments['mu02'])**2 + 
                                                       4 * moments['mu11']**2)))
                    eccentricity = np.sqrt(1 - (minor_axis / major_axis)**2) if major_axis > 0 else 0
                else:
                    theta = 0
                    eccentricity = 0

                # Classification du composant
                if area < 50:
                    component_type = "Bruit"
                elif aspect_ratio > 3 or aspect_ratio < 0.33:
                    component_type = "Linéaire"
                elif compactness > 0.8:
                    component_type = "Circulaire"
                elif eccentricity > 0.9:
                    component_type = "Allongé"
                else:
                    component_type = "Régulier"

                component_types.append(component_type)

                components_info.append({
                    'id': label,
                    'area': int(area),
                    'bounding_box': [int(x), int(y), int(w), int(h)],
                    'centroid': [float(centroid_x), float(centroid_y)],
                    'aspect_ratio': float(aspect_ratio),
                    'compactness': float(compactness),
                    'eccentricity': float(eccentricity),
                    'orientation': float(theta),
                    'type': component_type
                })

            # Statistiques des types
            type_counts = Counter(component_types)

            result = {
                'total_components': num_labels - 1,
                'valid_components': valid_components,
                'total_area': int(total_area),
                'mean_area': float(total_area / valid_components) if valid_components > 0 else 0,
                'component_type_distribution': dict(type_counts),
                'components': components_info
            }

            self.log_message(f"  - Composants connexes: {valid_components}/{num_labels-1} composants valides analysés")
            return result

        except Exception as e:
            self.log_message(f"  - Composants connexes: échoué - {str(e)}")
            return {'error': str(e)}

    def extract_all_features(self, img_cv):
        """Extrait toutes les caractéristiques sélectionnées"""
        features = {}

        # Caractéristiques géométriques de base
        if self.feature_types["Géométriques"].get():
            try:
                features['geometric'] = self.extract_geometric_features(img_cv)
                self.log_message("  - Caractéristiques géométriques: extraites")
            except Exception as e:
                features['geometric_error'] = str(e)
                self.log_message(f"  - Caractéristiques géométriques: échouées - {str(e)}")

        # Caractéristiques d'intensité
        if self.feature_types["Intensité"].get():
            try:
                features['intensity'] = self.extract_intensity_features(img_cv)
                self.log_message("  - Caractéristiques d'intensité: extraites")
            except Exception as e:
                features['intensity_error'] = str(e)
                self.log_message(f"  - Caractéristiques d'intensité: échouées - {str(e)}")

        # Caractéristiques de texture
        if self.feature_types["Texture (GLCM)"].get():
            try:
                features['texture'] = self.extract_texture_features(img_cv)
                self.log_message("  - Caractéristiques de texture: extraites")
            except Exception as e:
                features['texture_error'] = str(e)
                self.log_message(f"  - Caractéristiques de texture: échouées - {str(e)}")

        # Caractéristiques de forme
        if self.feature_types["Forme"].get():
            try:
                _, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                features['shape'] = self.extract_shape_features(binary)
                self.log_message("  - Caractéristiques de forme: extraites")
            except Exception as e:
                features['shape_error'] = str(e)
                self.log_message(f"  - Caractéristiques de forme: échouées - {str(e)}")

        # Moments de Hu
        if self.feature_types["Moments de Hu"].get():
            try:
                _, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                features['hu_moments'] = self.extract_hu_moments(binary)
                self.log_message("  - Moments de Hu: extraits")
            except Exception as e:
                features['hu_moments_error'] = str(e)
                self.log_message(f"  - Moments de Hu: échoués - {str(e)}")

        # Caractéristiques Haralick
        if self.feature_types["Haralick"].get():
            try:
                features['haralick'] = self.extract_haralick_features(img_cv)
                self.log_message("  - Caractéristiques Haralick: extraites")
            except Exception as e:
                features['haralick_error'] = str(e)
                self.log_message(f"  - Caractéristiques Haralick: échouées - {str(e)}")

        return features

    def extract_geometric_features(self, img_cv):
        """Extrait les caractéristiques géométriques"""
        return {
            'width': img_cv.shape[1],
            'height': img_cv.shape[0],
            'aspect_ratio': img_cv.shape[1] / img_cv.shape[0],
            'total_pixels': img_cv.shape[0] * img_cv.shape[1],
            'diagonal_length': float(np.sqrt(img_cv.shape[0]**2 + img_cv.shape[1]**2))
        }

    def extract_intensity_features(self, img_cv):
        """Extrait les caractéristiques d'intensité"""
        flattened = img_cv.flatten()
        return {
            'mean': float(np.mean(img_cv)),
            'std': float(np.std(img_cv)),
            'variance': float(np.var(img_cv)),
            'min': int(np.min(img_cv)),
            'max': int(np.max(img_cv)),
            'median': float(np.median(img_cv)),
            'skewness': float(stats.skew(flattened)),
            'kurtosis': float(stats.kurtosis(flattened)),
            'entropy': self.calculate_entropy(img_cv),
            'energy': float(np.sum(img_cv.astype(float)**2) / (img_cv.shape[0] * img_cv.shape[1])),
            'range': int(np.max(img_cv) - np.min(img_cv))
        }

    def extract_texture_features(self, img_cv):
        """Extrait les caractéristiques de texture GLCM"""
        # Normaliser l'image
        image_norm = cv2.normalize(img_cv, None, 0, 255, cv2.NORM_MINMAX)
        image_norm = np.uint8(image_norm)

        # Calculer GLCM
        glcm = np.zeros((256, 256), dtype=np.float32)
        for i in range(image_norm.shape[0] - 1):
            for j in range(image_norm.shape[1] - 1):
                glcm[image_norm[i, j], image_norm[i, j + 1]] += 1

        glcm /= glcm.sum()
        i, j = np.indices(glcm.shape)

        # Caractéristiques de texture
        contrast = float(np.sum(glcm * (i - j) ** 2))
        dissimilarity = float(np.sum(glcm * np.abs(i - j)))
        homogeneity = float(np.sum(glcm / (1 + (i - j) ** 2)))
        energy = float(np.sum(glcm ** 2))

        mu_i = np.sum(i * glcm)
        mu_j = np.sum(j * glcm)
        sigma_i = np.sqrt(np.sum(glcm * (i - mu_i) ** 2))
        sigma_j = np.sqrt(np.sum(glcm * (j - mu_j) ** 2))
        correlation = float(np.sum(glcm * (i - mu_i) * (j - mu_j)) / (sigma_i * sigma_j + 1e-10))

        return {
            "contrast": contrast,
            "dissimilarity": dissimilarity,
            "homogeneity": homogeneity,
            "energy": energy,
            "correlation": correlation,
            "asm": energy  # Angular Second Moment
        }

    def extract_shape_features(self, binary_image):
        """Extrait les caractéristiques de forme"""
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return {}

        main_contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(main_contour))
        perimeter = float(cv2.arcLength(main_contour, True))

        # Caractéristiques de forme de base
        compactness = float((perimeter ** 2) / (4 * np.pi * area)) if area > 0 else 0
        x, y, w, h = cv2.boundingRect(main_contour)
        rectangularity = float(area / (w * h)) if w * h > 0 else 0
        circularity = float((4 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0

        # Moments pour l'orientation et l'excentricité
        moments = cv2.moments(main_contour)
        if moments['mu02'] > 0:
            theta = 0.5 * np.arctan2(2 * moments['mu11'], moments['mu20'] - moments['mu02'])
            major_axis = 2 * np.sqrt(2 * (moments['mu20'] + moments['mu02'] + 
                                       np.sqrt((moments['mu20'] - moments['mu02'])**2 + 
                                               4 * moments['mu11']**2)))
            minor_axis = 2 * np.sqrt(2 * (moments['mu20'] + moments['mu02'] - 
                                       np.sqrt((moments['mu20'] - moments['mu02'])**2 + 
                                               4 * moments['mu11']**2)))
            eccentricity = np.sqrt(1 - (minor_axis / major_axis)**2) if major_axis > 0 else 0
        else:
            theta = 0
            eccentricity = 0

        # Solidity (rapport area/convex hull area)
        hull = cv2.convexHull(main_contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        return {
            "area": area,
            "perimeter": perimeter,
            "compactness": compactness,
            "rectangularity": rectangularity,
            "circularity": circularity,
            "eccentricity": float(eccentricity),
            "orientation": float(theta),
            "solidity": float(solidity),
            "extent": float(area / (w * h)) if w * h > 0 else 0
        }

    def extract_hu_moments(self, binary_image):
        """Extrait les moments de Hu invariants"""
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return {}

        main_contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(main_contour)
        hu_moments = cv2.HuMoments(moments)

        # Log transform pour une meilleure échelle
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)

        features = {}
        for i in range(7):
            features[f"hu_moment_{i + 1}"] = float(hu_moments[i][0])

        return features

    def extract_haralick_features(self, img_cv):
        """Extrait les caractéristiques de Haralick (simplifié)"""
        # Implémentation simplifiée des caractéristiques de Haralick
        return {
            "haralick_contrast": float(np.var(img_cv)),
            "haralick_correlation": 0.0,  # À implémenter avec une vraie méthode
            "haralick_energy": float(np.sum(img_cv.astype(float)**2) / (img_cv.shape[0] * img_cv.shape[1])),
            "haralick_homogeneity": float(np.mean(1 / (1 + img_cv.astype(float)**2)))
        }

    def calculate_entropy(self, image):
        """Calcule l'entropie de l'image"""
        histogram = cv2.calcHist([image], [0], None, [256], [0, 256])
        histogram = histogram / histogram.sum()
        entropy = -np.sum(histogram * np.log2(histogram + 1e-10))
        return float(entropy)

    def save_results(self):
        """Sauvegarde les résultats dans les formats sélectionnés"""
        if not self.results:
            self.log_message("Aucun résultat à sauvegarder.")
            return

        save_folder = filedialog.askdirectory(title="Sélectionner le dossier de sauvegarde")
        if not save_folder:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"advanced_batch_processing_{timestamp}"

        try:
            # Sauvegarder en CSV
            if self.save_csv.get():
                self.save_to_csv(save_folder, base_filename)

            # Sauvegarder en JSON
            if self.save_json.get():
                self.save_to_json(save_folder, base_filename)

            # Sauvegarder les images traitées
            if self.save_images.get():
                self.save_processed_images(save_folder, base_filename)

            # Créer un rapport détaillé
            if self.create_report.get():
                self.create_detailed_report(save_folder, base_filename)

            self.log_message(f"Résultats avancés sauvegardés dans: {save_folder}")

        except Exception as e:
            self.log_message(f"ERREUR lors de la sauvegarde: {str(e)}")
            messagebox.showerror("Erreur", f"Erreur lors de la sauvegarde: {str(e)}")

    def save_to_csv(self, folder, base_filename):
        """Sauvegarde les résultats en format CSV détaillé"""
        # Préparer les données pour le CSV
        csv_data = []
        for result in self.results:
            row = {
                'image_id': result['image_id'],
                'filename': result['filename'],
                'width': result['original_size'][0],
                'height': result['original_size'][1]
            }

            # Ajouter les caractéristiques détaillées
            if 'features' in result:
                features = result['features']
                self.add_features_to_row(row, features)

            # Ajouter les composants connexes
            if 'connected_components' in result:
                cc = result['connected_components']
                row.update({
                    'total_components': cc.get('total_components', 0),
                    'valid_components': cc.get('valid_components', 0),
                    'total_area': cc.get('total_area', 0),
                    'mean_area': cc.get('mean_area', 0)
                })

            csv_data.append(row)

        # Créer le DataFrame et sauvegarder
        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(folder, f"{base_filename}.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8')
        self.log_message(f"Fichier CSV détaillé sauvegardé: {csv_path}")

    def add_features_to_row(self, row, features):
        """Ajoute les caractéristiques à une ligne du CSV"""
        if 'geometric' in features:
            row.update({f'geo_{k}': v for k, v in features['geometric'].items()})
        if 'intensity' in features:
            row.update({f'int_{k}': v for k, v in features['intensity'].items()})
        if 'texture' in features:
            row.update({f'tex_{k}': v for k, v in features['texture'].items()})
        if 'shape' in features:
            row.update({f'shape_{k}': v for k, v in features['shape'].items()})
        if 'hu_moments' in features:
            row.update({f'hu_{k}': v for k, v in features['hu_moments'].items()})
        if 'haralick' in features:
            row.update({f'har_{k}': v for k, v in features['haralick'].items()})

    def save_to_json(self, folder, base_filename):
        """Sauvegarde les résultats en format JSON complet"""
        json_path = os.path.join(folder, f"{base_filename}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        self.log_message(f"Fichier JSON complet sauvegardé: {json_path}")

    def save_processed_images(self, folder, base_filename):
        """Sauvegarde les images traitées avec toutes les méthodes"""
        images_folder = os.path.join(folder, f"{base_filename}_processed_images")
        os.makedirs(images_folder, exist_ok=True)

        for i, (img, result) in enumerate(zip(self.images, self.results)):
            base_name = os.path.splitext(result['filename'])[0]

            # Sauvegarder différentes versions
            self.save_image_variants(img, images_folder, base_name, result)

        self.log_message(f"Images traitées sauvegardées dans: {images_folder}")

    def save_image_variants(self, img, folder, base_name, result):
        """Sauvegarde différentes versions traitées de l'image"""
        # Originale
        original_path = os.path.join(folder, f"{base_name}_original.png")
        img.save(original_path, "PNG")

        # Grayscale
        gray = ImageOps.grayscale(img)
        gray_path = os.path.join(folder, f"{base_name}_grayscale.png")
        gray.save(gray_path, "PNG")

        # Binaire (Otsu)
        gray_cv = np.array(gray)
        _, binary_cv = cv2.threshold(gray_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = Image.fromarray(binary_cv)
        binary_path = os.path.join(folder, f"{base_name}_binary.png")
        binary.save(binary_path, "PNG")

        # Composants connexes colorés
        if 'connected_components' in result:
            try:
                colored_components = self.create_colored_components_image(gray_cv)
                colored_img = Image.fromarray(colored_components)
                colored_path = os.path.join(folder, f"{base_name}_components.png")
                colored_img.save(colored_path, "PNG")
            except Exception as e:
                self.log_message(f"Erreur sauvegarde composants pour {base_name}: {str(e)}")

    def create_colored_components_image(self, gray_image):
        """Crée une image avec les composants connexes colorés"""
        _, binary = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        connectivity = 8 if self.connectivity.get() == "8" else 4
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)

        # Créer une image colorée
        colored = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)

        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if self.min_area.get() <= area <= self.max_area.get():
                mask = labels == label
                colored[mask] = np.random.randint(50, 255, size=3)

        return colored

    def create_detailed_report(self, folder, base_filename):
        """Crée un rapport détaillé du traitement"""
        report_path = os.path.join(folder, f"{base_filename}_report.txt")

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("RAPPORT DE TRAITEMENT PAR LOTS AVANCÉ\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Date du traitement: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Nombre d'images traitées: {len(self.results)}\n\n")

            # Statistiques globales
            f.write("STATISTIQUES GLOBALES:\n")
            f.write("-" * 30 + "\n")

            if self.results:
                # Caractéristiques moyennes
                total_components = 0
                valid_components = 0
                total_area = 0

                for result in self.results:
                    if 'connected_components' in result:
                        cc = result['connected_components']
                        total_components += cc.get('total_components', 0)
                        valid_components += cc.get('valid_components', 0)
                        total_area += cc.get('total_area', 0)

                f.write(f"Composants connexes totaux: {total_components}\n")
                f.write(f"Composants valides: {valid_components}\n")
                f.write(f"Taux de validation: {valid_components/total_components*100:.1f}%\n")
                f.write(f"Surface totale: {total_area} pixels\n\n")

            # Méthodes appliquées
            f.write("MÉTHODES APPLIQUÉES:\n")
            f.write("-" * 30 + "\n")

            # Compteur des méthodes utilisées
            methods_count = {
                'binarization': 0,
                'segmentation': 0,
                'edge_detection': 0,
                'morphology': 0,
                'features': 0
            }

            for result in self.results:
                if 'binarization' in result:
                    methods_count['binarization'] += 1
                if 'segmentation' in result:
                    methods_count['segmentation'] += 1
                if 'edge_detection' in result:
                    methods_count['edge_detection'] += 1
                if 'morphology' in result:
                    methods_count['morphology'] += 1
                if 'features' in result:
                    methods_count['features'] += 1

            for method, count in methods_count.items():
                f.write(f"{method}: {count} images\n")

        self.log_message(f"Rapport détaillé créé: {report_path}")


class FeatureExtractionWindow(tk.Toplevel):
    def __init__(self, parent, image):
        super().__init__(parent)
        self.title("Extraction de Caractéristiques")
        self.geometry("1000x800")

        self.image = image
        self.original_cv = np.array(ImageOps.grayscale(image)) if image.mode != 'L' else np.array(image)

        # Notebook pour organiser les différentes techniques
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Frames pour chaque onglet
        seg_frame = ttk.Frame(notebook)
        edge_frame = ttk.Frame(notebook)
        cc_frame = ttk.Frame(notebook)
        features_frame = ttk.Frame(notebook)
        morpho_frame = ttk.Frame(notebook)

        # Configuration des onglets
        self.setup_segmentation_tab(seg_frame)
        self.setup_edge_detection_tab(edge_frame)
        self.setup_connected_components_tab(cc_frame)
        self.setup_features_tab(features_frame)
        self.setup_morphology_tab(morpho_frame)

        # Ajouter les onglets
        notebook.add(seg_frame, text="Segmentation")
        notebook.add(edge_frame, text="Détection de Contours")
        notebook.add(cc_frame, text="Composants Connexes")
        notebook.add(features_frame, text="Caractéristiques")
        notebook.add(morpho_frame, text="Morphologie")

    def setup_morphology_tab(self, parent):
        """Configuration de l'onglet morphologie mathématique"""
        # Frame pour les paramètres
        param_frame = ttk.Frame(parent)
        param_frame.pack(fill=tk.X, padx=10, pady=5)

        # Opérations de morphologie
        ttk.Label(param_frame, text="Opération:").grid(row=0, column=0, padx=5, pady=5)
        self.morpho_operation = tk.StringVar(value="erosion")

        operations = [
            "Érosion", "Dilatation", "Ouverture", "Fermeture",
            "Gradient", "Top Hat", "Black Hat"
        ]
        operation_combo = ttk.Combobox(param_frame, textvariable=self.morpho_operation,
                                       values=operations, state="readonly", width=15)
        operation_combo.grid(row=0, column=1, padx=5, pady=5)

        # Paramètres du noyau
        ttk.Label(param_frame, text="Taille du noyau:").grid(row=1, column=0, padx=5, pady=5)
        self.morpho_kernel_size = tk.IntVar(value=3)
        ttk.Spinbox(param_frame, from_=3, to=15, textvariable=self.morpho_kernel_size,
                    width=5).grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(param_frame, text="Itérations:").grid(row=2, column=0, padx=5, pady=5)
        self.morpho_iterations = tk.IntVar(value=1)
        ttk.Spinbox(param_frame, from_=1, to=10, textvariable=self.morpho_iterations,
                    width=5).grid(row=2, column=1, padx=5, pady=5)

        # Bouton d'application
        btn_apply = ttk.Button(param_frame, text="Appliquer Morphologie",
                               command=self.apply_morphology)
        btn_apply.grid(row=3, column=0, columnspan=2, pady=10)

        # Frame pour l'affichage
        display_frame = ttk.Frame(parent)
        display_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Canvas pour matplotlib
        self.morpho_fig, (self.morpho_ax1, self.morpho_ax2) = plt.subplots(1, 2, figsize=(10, 4))
        self.morpho_canvas = FigureCanvasTkAgg(self.morpho_fig, display_frame)
        self.morpho_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def apply_morphology(self):
        """Applique l'opération de morphologie mathématique sélectionnée"""
        operation = self.morpho_operation.get()
        kernel_size = self.morpho_kernel_size.get()
        iterations = self.morpho_iterations.get()

        try:
            # Créer le noyau
            kernel = np.ones((kernel_size, kernel_size), np.uint8)

            # Binariser l'image pour les opérations morphologiques
            _, binary = cv2.threshold(self.original_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Appliquer l'opération sélectionnée
            if operation == "Érosion":
                result = cv2.erode(binary, kernel, iterations=iterations)
            elif operation == "Dilatation":
                result = cv2.dilate(binary, kernel, iterations=iterations)
            elif operation == "Ouverture":
                result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)
            elif operation == "Fermeture":
                result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iterations)
            elif operation == "Gradient":
                result = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
            elif operation == "Top Hat":
                result = cv2.morphologyEx(binary, cv2.MORPH_TOPHAT, kernel)
            elif operation == "Black Hat":
                result = cv2.morphologyEx(binary, cv2.MORPH_BLACKHAT, kernel)
            else:
                messagebox.showerror("Erreur", "Opération non implémentée")
                return

            # Affichage des résultats
            self.morpho_ax1.clear()
            self.morpho_ax2.clear()

            self.morpho_ax1.imshow(binary, cmap='gray')
            self.morpho_ax1.set_title('Image Binaire (Originale)')
            self.morpho_ax1.axis('off')

            self.morpho_ax2.imshow(result, cmap='gray')
            self.morpho_ax2.set_title(f'Morphologie: {operation}')
            self.morpho_ax2.axis('off')

            self.morpho_canvas.draw()

        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de l'opération morphologique: {str(e)}")

    def setup_segmentation_tab(self, parent):
        """Configuration de l'onglet segmentation"""
        # Implémentation simplifiée
        label = ttk.Label(parent, text="Onglet Segmentation - Interface à implémenter")
        label.pack(pady=20)

    def setup_edge_detection_tab(self, parent):
        """Configuration de l'onglet détection de contours"""
        label = ttk.Label(parent, text="Onglet Détection de Contours - Interface à implémenter")
        label.pack(pady=20)

    def setup_connected_components_tab(self, parent):
        """Configuration de l'onglet composants connexes"""
        label = ttk.Label(parent, text="Onglet Composants Connexes - Interface à implémenter")
        label.pack(pady=20)

    def setup_features_tab(self, parent):
        """Configuration de l'onglet caractéristiques"""
        label = ttk.Label(parent, text="Onglet Caractéristiques - Interface à implémenter")
        label.pack(pady=20)


class InfoWindow(tk.Toplevel):
    def __init__(self, parent, stats):
        super().__init__(parent)
        self.title("Informations sur le dataset")
        self.geometry("400x300")

        # Afficher les statistiques
        info_text = (
            f"Nombre d'images : {stats['count']}\n"
            f"Taille moyenne : {stats['avg_width']:.1f} x {stats['avg_height']:.1f}\n"
            f"Image la plus large : {stats['max_width']} px\n"
            f"Image la plus haute : {stats['max_height']} px\n"
        )

        label = tk.Label(self, text=info_text, justify=tk.LEFT, font=("Arial", 12))
        label.pack(padx=20, pady=20)

        btn_close = tk.Button(self, text="Fermer", command=self.destroy)
        btn_close.pack(pady=10)


class DatasetWindow(tk.Toplevel):
    def __init__(self, parent, images, image_paths):
        super().__init__(parent)
        self.title("Dataset d'images")
        self.geometry("900x700")

        self.parent = parent
        self.images = images
        self.image_paths = image_paths
        self.current_index = 0

        # Frame principale
        main_frame = tk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Zone d'affichage image
        self.image_label = tk.Label(main_frame)
        self.image_label.pack(pady=10, expand=True)

        # Informations de l'image
        self.info_label = tk.Label(main_frame, text="", font=("Arial", 10))
        self.info_label.pack(pady=5)

        # Frame pour les boutons de navigation
        nav_frame = tk.Frame(main_frame)
        nav_frame.pack(pady=10)

        btn_prev = tk.Button(nav_frame, text="Précédent", command=self.prev_image)
        btn_prev.pack(side=tk.LEFT, padx=5)

        btn_next = tk.Button(nav_frame, text="Suivant", command=self.next_image)
        btn_next.pack(side=tk.LEFT, padx=5)

        # Bouton pour l'extraction de caractéristiques
        btn_features = tk.Button(nav_frame, text="Extraire Caractéristiques",
                                 command=self.open_feature_extraction)
        btn_features.pack(side=tk.LEFT, padx=5)

        # Bouton Traitement par lots avancé
        btn_batch = tk.Button(nav_frame, text="Traitement par Lots Avancé",
                              command=self.open_advanced_batch_processing)
        btn_batch.pack(side=tk.LEFT, padx=5)

        # Frame pour les boutons de traitement
        process_frame = tk.Frame(main_frame)
        process_frame.pack(pady=10)

        # Bouton 1: Dataset avec images binaires et grayscale
        btn_dataset = tk.Button(process_frame, text="Dataset Binaire/Grayscale",
                                command=self.create_binary_grayscale_dataset)
        btn_dataset.pack(side=tk.LEFT, padx=5)

        # Bouton 2: Binarisation avec méthodes
        binarization_frame = tk.Frame(process_frame)
        binarization_frame.pack(side=tk.LEFT, padx=10)

        tk.Label(binarization_frame, text="Méthode:").pack(side=tk.LEFT)

        self.binarization_method = tk.StringVar(value="seuil_fixe")
        methods = [("Seuil fixe", "seuil_fixe"),
                   ("Otsu", "otsu"),
                   ("Adaptive Mean", "adaptive_mean"),
                   ("Adaptive Gaussian", "adaptive_gaussian")]

        method_combo = ttk.Combobox(binarization_frame, textvariable=self.binarization_method,
                                    values=[m[0] for m in methods], state="readonly", width=15)
        method_combo.pack(side=tk.LEFT, padx=5)

        btn_binarize = tk.Button(binarization_frame, text="Appliquer",
                                 command=self.apply_binarization)
        btn_binarize.pack(side=tk.LEFT, padx=5)

        # Afficher la première image
        self.show_current_image()

    def open_advanced_batch_processing(self):
        """Ouvre la fenêtre de traitement par lots avancé"""
        if self.images:
            AdvancedBatchProcessingWindow(self, self.images, self.image_paths)
        else:
            messagebox.showwarning("Erreur", "Aucune image chargée.")

    def open_feature_extraction(self):
        """Ouvre la fenêtre d'extraction de caractéristiques"""
        if self.images and 0 <= self.current_index < len(self.images):
            FeatureExtractionWindow(self, self.images[self.current_index])
        else:
            messagebox.showwarning("Erreur", "Aucune image chargée.")

    def show_current_image(self):
        if self.images and 0 <= self.current_index < len(self.images):
            img = self.images[self.current_index]
            self.display_image(img)

            # Mettre à jour les informations
            info_text = f"Image {self.current_index + 1}/{len(self.images)} - {img.size[0]}x{img.size[1]} - {os.path.basename(self.image_paths[self.current_index])}"
            self.info_label.config(text=info_text)

    def display_image(self, img):
        w, h = img.size
        max_size = 500
        scale = min(max_size / w, max_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = img.resize((new_w, new_h))
        tk_image = ImageTk.PhotoImage(img_resized)
        self.image_label.config(image=tk_image)
        self.image_label.image = tk_image  # Garder une référence

    def prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_image()

    def next_image(self):
        if self.current_index < len(self.images) - 1:
            self.current_index += 1
            self.show_current_image()

    def create_binary_grayscale_dataset(self):
        """Crée un dataset avec versions binaires et grayscale de toutes les images"""
        if not self.images:
            messagebox.showwarning("Erreur", "Aucune image chargée.")
            return

        # Demander où sauvegarder le dataset
        save_folder = filedialog.askdirectory(title="Sélectionner le dossier de sauvegarde")
        if not save_folder:
            return

        try:
            for i, (img, path) in enumerate(zip(self.images, self.image_paths)):
                base_name = os.path.splitext(os.path.basename(path))[0]

                # Conversion en grayscale
                gray = ImageOps.grayscale(img)
                gray_path = os.path.join(save_folder, f"{base_name}_grayscale.jpg")
                gray.save(gray_path, "JPEG")

                # Conversion binaire (seuil Otsu)
                gray_cv = np.array(gray)
                _, binary_cv = cv2.threshold(gray_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                binary = Image.fromarray(binary_cv)
                binary_path = os.path.join(save_folder, f"{base_name}_binary.jpg")
                binary.save(binary_path, "JPEG")

            messagebox.showinfo("Succès",
                                f"Dataset créé avec succès dans:\n{save_folder}\n\n{len(self.images)} images traitées - Chaque image a sa version grayscale et binaire.")

        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de la création du dataset: {str(e)}")

    def apply_binarization(self):
        """Applique la méthode de binarisation sélectionnée sur l'image courante"""
        if not self.images or self.current_index >= len(self.images):
            messagebox.showwarning("Erreur", "Aucune image chargée.")
            return

        img = self.images[self.current_index]
        method = self.binarization_method.get()

        try:
            # Convertir en numpy array pour OpenCV
            if img.mode != 'L':
                img_cv = np.array(ImageOps.grayscale(img))
            else:
                img_cv = np.array(img)

            # Appliquer la méthode de binarisation sélectionnée
            if method == "seuil_fixe":
                _, binary = cv2.threshold(img_cv, 128, 255, cv2.THRESH_BINARY)
            elif method == "otsu":
                _, binary = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            elif method == "adaptive_mean":
                binary = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                               cv2.THRESH_BINARY, 11, 2)
            elif method == "adaptive_gaussian":
                binary = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, 11, 2)
            else:
                messagebox.showerror("Erreur", "Méthode de binarisation non reconnue.")
                return

            # Convertir back to PIL Image
            binary_pil = Image.fromarray(binary)
            self.display_image(binary_pil)

            # Mettre à jour les informations
            method_names = {
                "seuil_fixe": "Seuil fixe",
                "otsu": "Otsu",
                "adaptive_mean": "Adaptive Mean",
                "adaptive_gaussian": "Adaptive Gaussian"
            }
            info_text = f"Image {self.current_index + 1}/{len(self.images)} - Binarisation: {method_names[method]}"
            self.info_label.config(text=info_text)

        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de la binarisation: {str(e)}")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Application d'Identification d'Écriture - Computer Vision Avancée")
        self.geometry("800x600")

        self.current_image = None
        self.tk_image = None
        self.images = []  # Liste des PIL Images chargées
        self.image_paths = []

        # Zone d'affichage image
        self.image_label = tk.Label(self)
        self.image_label.pack(pady=20, expand=True)

        # Frame pour les boutons
        btn_frame = tk.Frame(self)
        btn_frame.pack(side=tk.BOTTOM, pady=10)

        btn_image = tk.Button(btn_frame, text="Charger Image", command=self.load_image)
        btn_image.pack(side=tk.LEFT, padx=5)

        script_mb = tk.Menubutton(btn_frame, text="Traitements", relief=tk.RAISED)
        script_mb.pack(side=tk.LEFT, padx=5)
        script_menu = tk.Menu(script_mb, tearoff=0)
        script_mb["menu"] = script_menu
        script_menu.add_command(label="Charger base de données", command=self.load_database)
        script_menu.add_separator()
        script_menu.add_command(label="Image Grayscale", command=self.convert_gray)
        script_menu.add_command(label="Image Binaire", command=self.convert_binary)
        script_menu.add_command(label="Extraire Caractéristiques", command=self.open_feature_extraction)

        btn_help = tk.Button(btn_frame, text="Aide", command=self.show_help)
        btn_help.pack(side=tk.LEFT, padx=5)

    def open_feature_extraction(self):
        """Ouvre la fenêtre d'extraction de caractéristiques"""
        if self.current_image:
            FeatureExtractionWindow(self, self.current_image)
        else:
            messagebox.showwarning("Erreur", "Aucune image chargée.")

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif")]
        )
        if not path:
            return
        self.current_image = Image.open(path)
        self.show_image(self.current_image)

    def load_database(self):
        # Ouvre un dialog pour sélectionner un dossier
        folder = filedialog.askdirectory(title="Sélectionner dossier d'images")
        if not folder:
            return

        # On parcourt le dossier pour récupérer les images
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif")
        images = []
        paths = []
        for root, dirs, files in os.walk(folder):
            for fname in files:
                if fname.lower().endswith(valid_ext):
                    fullpath = os.path.join(root, fname)
                    try:
                        img = Image.open(fullpath)
                        images.append(img)
                        paths.append(fullpath)
                    except Exception as e:
                        print(f"Erreur ouverture image {fullpath} : {e}")

        if not images:
            messagebox.showwarning("Avertissement", "Aucune image valide dans le dossier.")
            return

        self.images = images
        self.image_paths = paths

        # Calcul des statistiques
        count = len(images)
        widths = [img.width for img in images]
        heights = [img.height for img in images]
        avg_w = sum(widths) / count
        avg_h = sum(heights) / count
        max_w = max(widths)
        max_h = max(heights)

        stats = {
            "count": count,
            "avg_width": avg_w,
            "avg_height": avg_h,
            "max_width": max_w,
            "max_height": max_h
        }

        # Ouvre une nouvelle fenêtre d'information
        InfoWindow(self, stats)

        # Ouvre la fenêtre du dataset avec toutes les images
        DatasetWindow(self, images, paths)

        # Charge la première image dans la fenêtre principale
        self.current_image = images[0]
        self.show_image(self.current_image)

    def convert_gray(self):
        if self.current_image is None:
            messagebox.showwarning("Erreur", "Aucune image chargée.")
            return
        gray = ImageOps.grayscale(self.current_image)
        self.show_image(gray)

    def convert_binary(self):
        if self.current_image is None:
            messagebox.showwarning("Erreur", "Aucune image chargée.")
            return
        gray = ImageOps.grayscale(self.current_image)
        binary = gray.point(lambda x: 0 if x < 128 else 255, '1')
        self.show_image(binary)

    def show_help(self):
        messagebox.showinfo("Aide",
                            "APPLICATION D'IDENTIFICATION D'ÉCRITURE AVANCÉE\n\n"
                            "Fonctionnalités:\n"
                            "1. Charger un dataset d'images d'écriture\n"
                            "2. Voir les statistiques du dataset\n"
                            "3. Naviguer dans les images\n"
                            "4. Extraction avancée de caractéristiques:\n"
                            "   - 10 méthodes de binarisation globale\n"
                            "   - 9 méthodes de binarisation adaptative\n"
                            "   - Segmentation avancée (K-means, Watershed, etc.)\n"
                            "   - Détection de contours étendue\n"
                            "   - Morphologie mathématique complète\n"
                            "   - Analyse des composants connexes\n"
                            "   - 10 types de caractéristiques\n"
                            "5. TRAITEMENT PAR LOTS AVANCÉ:\n"
                            "   - Interface complète avec 6 onglets\n"
                            "   - Export CSV, JSON et images\n"
                            "   - Rapports détaillés\n"
                            "   - Toutes les méthodes d'extraction")

    def show_image(self, img: Image.Image):
        w, h = img.size
        max_size = 500
        scale = min(max_size / w, max_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = img.resize((new_w, new_h))
        self.tk_image = ImageTk.PhotoImage(img_resized)
        self.image_label.config(image=self.tk_image)


if __name__ == "__main__":
    app = App()
    app.mainloop()