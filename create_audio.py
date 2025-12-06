import pyttsx3

engine = pyttsx3.init()
engine.save_to_file("Warning! Missing helmet detected.", "helmet_warning.wav")
engine.runAndWait()

print("Audio file created: helmet_warning.wav")
