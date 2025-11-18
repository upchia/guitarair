import tkinter as tk
from tkinter import messagebox, ttk
import threading
import pygame
import app  # your Air Guitar main script
from scipy.io.wavfile import read
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

pygame.init()
pygame.mixer.init()

class AirGuitarGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎸 TININIW Launcher")
        self.root.geometry("900x500")
        self.root.resizable(False, False)
        self.create_main_menu()

    # --------------------------
    # MAIN MENU SCREEN
    # --------------------------
    def create_main_menu(self):
        self.clear_window()
        frame = tk.Frame(self.root, bg="white")
        frame.pack(fill="both", expand=True)

        tk.Label(frame, text="🎸 TININIW", font=("Helvetica", 40, "bold"), bg="white").pack(pady=20)

        tk.Button(frame, text="Start Air Guitar", font=("Helvetica", 20),
                  bg="green", fg="white", width=25, command=self.start_air_guitar_thread).pack(pady=20)

        tk.Button(frame, text="View Waveforms", font=("Helvetica", 18),
                  bg="#008CBA", fg="white", width=25, command=self.open_waveform_window).pack(pady=15)

        tk.Button(frame, text="Instructions", font=("Helvetica", 16),
                  bg="#555", fg="white", width=25, command=self.show_instructions).pack(pady=15)

        tk.Button(frame, text="Exit", font=("Helvetica", 18),
                  bg="red", fg="white", width=25, command=self.root.destroy).pack(pady=15)

    # --------------------------
    # AIR GUITAR THREAD
    # --------------------------
    def start_air_guitar_thread(self):
        threading.Thread(target=app.main, daemon=True).start()
        messagebox.showinfo("Air Guitar", "Air Guitar is running! Use your webcam to strum.\nPress 'q' in the camera window to stop.")

    # --------------------------
    # WAVEFORM VIEWER
    # --------------------------
    def open_waveform_window(self):
        wave_win = tk.Toplevel(self.root)
        wave_win.title("Waveform Viewer")
        wave_win.geometry("900x700")

        main_frame = tk.Frame(wave_win)
        main_frame.pack(fill="both", expand=True)

        canvas = tk.Canvas(main_frame)
        canvas.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        plot_frame = tk.Frame(canvas)
        canvas.create_window((0, 0), window=plot_frame, anchor="nw")

        chord_files = [
            ("C Major", "audio/sounds_C_Major.wav"),
            ("D Minor", "audio/sounds_D_Minor.wav"),
            ("E Minor", "audio/sounds_E_Minor.wav"),
            ("F Major", "audio/sounds_F_Major.wav"),
            ("G Major", "audio/sounds_G_Major.wav"),
            ("A Minor", "audio/sounds_A_Minor.wav")
        ]

        for name, filename in chord_files:
            try:
                fig_wave, fig_fft = self.plot_wave_fft(filename, name)

                # Waveform
                canvas_wave = FigureCanvasTkAgg(fig_wave, master=plot_frame)
                canvas_wave.draw()
                canvas_wave.get_tk_widget().pack(pady=10)

                # FFT
                canvas_fft = FigureCanvasTkAgg(fig_fft, master=plot_frame)
                canvas_fft.draw()
                canvas_fft.get_tk_widget().pack(pady=10)

                # Play button
                tk.Button(plot_frame, text=f"Play {name}", font=("Helvetica", 12),
                          command=lambda f=filename: pygame.mixer.Sound(f).play()).pack(pady=5)

                tk.Label(plot_frame, text="------------------------------------------").pack(pady=5)

            except Exception as e:
                tk.Label(plot_frame, text=f"Error loading {filename}: {e}", fg="red").pack()

    def plot_wave_fft(self, filename, title):
        # Load WAV
        sample_rate, data = read(filename)
        if len(data.shape) > 1:  # stereo → mono
            data = data[:,0]
        time = np.linspace(0, len(data)/sample_rate, num=len(data))

        # Waveform figure
        fig_wave = plt.Figure(figsize=(8,2), dpi=100)
        ax1 = fig_wave.add_subplot(111)
        ax1.plot(time, data)
        ax1.set_title(f"{title} - Waveform")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Amplitude")
        ax1.grid(True)

        # FFT figure
        N = len(data)
        yf = np.fft.fft(data)
        xf = np.fft.fftfreq(N, 1/sample_rate)

        fig_fft = plt.Figure(figsize=(8,2), dpi=100)
        ax2 = fig_fft.add_subplot(111)
        ax2.plot(xf[:N//2], np.abs(yf[:N//2]))
        ax2.set_title(f"{title} - Frequency Spectrum (FFT)")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Amplitude")
        ax2.grid(True)

        return fig_wave, fig_fft

    # --------------------------
    # INSTRUCTIONS
    # --------------------------
    def show_instructions(self):
        messagebox.showinfo(
            "How to Play 🎸",
            "1. Use LEFT hand to show chords (0–5 fingers).\n"
            "2. Use RIGHT hand to strum downwards.\n"
            "3. Webcam must detect both hands.\n"
            "4. Press 'q' in the webcam window to return.\n"
            "5. Have fun!"
        )

    # --------------------------
    # UTILITY - CLEAR SCREEN
    # --------------------------
    def clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()

# --------------------------
# RUN GUI
# --------------------------
root = tk.Tk()
gui = AirGuitarGUI(root)
root.mainloop()
