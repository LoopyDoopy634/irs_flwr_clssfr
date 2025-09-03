#This is a basic script to create a webpage and show a message.

from flask import Flask, render_template   #These modules are used for creating the webpage.

app = Flask(__name__)   #Creates a Flask instance.

@app.route('/')   #Defines a route for the homepage of the app at the URL '/'

#This function will run whenever the application is started.
def home():
    return "Hello, World! This is my Iris Classifier!"

#This block of code helps to run the file through the 'python app.py' or 'flask run' command.
if __name__ == '__main__':
    app.run(debug=True)