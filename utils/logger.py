import csv
import os

class Logger:
    def __init__(self, filename="results.csv"):
        self.filename = filename
        self.file_exists = os.path.isfile(self.filename)

    def log(self, data):
        with open(self.filename, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=data.keys())
            
            if not self.file_exists:
                writer.writeheader()
                self.file_exists = True
                
            writer.writerow(data)