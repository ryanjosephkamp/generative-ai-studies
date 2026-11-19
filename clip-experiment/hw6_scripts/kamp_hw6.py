# kamp_hw6.py
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 6 – CLIP (Chapter 3 of Hands-on GenAI)
# Date: February 04, 2026
# Main script for HW6 CLIP classification experiment

"""
CLIP Zero-Shot Image Classification Experiment

This script extends GA6B.py to perform zero-shot image classification
on 100 images across 10 categories using OpenAI's CLIP model.

Each image is classified against 6 prompts of varying accuracy,
and results are saved to CSV for analysis.
"""

import os
import sys
import json
import csv
import hashlib
import platform
import requests
from datetime import datetime
import numpy
import PIL
import torch
import transformers
from PIL import Image
from io import BytesIO
from transformers import CLIPModel, CLIPProcessor

# ============================================================================
# CONFIGURATION
# ============================================================================

# Get the base directory (parent of hw6_scripts)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

# Paths
IMAGES_DIR = os.path.join(BASE_DIR, "HW6_images")
PROMPTS_FILE = os.path.join(BASE_DIR, "img_prompts.json")
RESULTS_CSV = os.path.join(BASE_DIR, "results.csv")
PRINTOUT_FILE = os.path.join(BASE_DIR, "HW6_PRINTOUT.txt")
PRINTOUT_IMAGES_FILE = os.path.join(BASE_DIR, "HW6_PRINTOUT_IMAGES.md")
PHOTO_MANIFEST = os.path.join(BASE_DIR, "study", "photos.csv")

# Checkpoint, pinned to the Hugging Face revision that reproduces the reported run
MODEL_NAME = "openai/clip-vit-large-patch14"
MODEL_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"

# Header for console/file output
HEADER = """
======================================================================
Author: Ryan Kamp
Affiliation: Department of Computer Science, University of Cincinnati
Location: Cincinnati, OH, USA
GitHub: https://github.com/ryanjosephkamp
Course: CS6078 Generative AI
Assignment: Assignment 6 – CLIP (Chapter 3 of Hands-on GenAI)
Date: February 04, 2026
kamp_hw6.py Printout
======================================================================
"""

# 10 Image Categories
CATEGORIES = [
    "animals",
    "vehicles",
    "food",
    "architecture",
    "nature",
    "sports",
    "technology",
    "instruments",
    "clothing",
    "space"
]

# Image URLs for each category (10 per category = 100 total)
# Photos from Unsplash's image CDN (images.unsplash.com), under the Unsplash License.
# The URL comments are the labels the photos were requested under; several do not
# match the photos (see study/photos.csv).
IMAGE_URLS = {
    "animals": [
        "https://images.unsplash.com/photo-1546182990-dffeafbe841d?w=400",  # Lion
        "https://images.unsplash.com/photo-1557050543-4d5f4e07ef46?w=400",  # Elephant
        "https://images.unsplash.com/photo-1425082661705-1834bfd09dca?w=400",  # Hamster
        "https://images.unsplash.com/photo-1518791841217-8f162f1e1131?w=400",  # Cat
        "https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=400",  # Dog
        "https://images.unsplash.com/photo-1535591273668-578e31182c4f?w=400",  # Fish
        "https://images.unsplash.com/photo-1552728089-57bdde30beb3?w=400",  # Parrot
        "https://images.unsplash.com/photo-1559253664-ca249d4608c6?w=400",  # Zebra
        "https://images.unsplash.com/photo-1504173010664-32509aeebb62?w=400",  # Penguin
        "https://images.unsplash.com/photo-1437622368342-7a3d73a34c8f?w=400",  # Turtle
    ],
    "vehicles": [
        "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=400",  # Classic car
        "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=400",  # Motorcycle
        "https://images.unsplash.com/photo-1544620347-c4fd4a3d5957?w=400",  # Bus
        "https://images.unsplash.com/photo-1474487548417-781cb71495f3?w=400",  # Train
        "https://images.unsplash.com/photo-1559825481-12a05cc00344?w=400",  # Boat
        "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=400",  # Airplane
        "https://images.unsplash.com/photo-1571068316344-75bc76f77890?w=400",  # Truck
        "https://images.unsplash.com/photo-1485965120184-e220f721d03e?w=400",  # Bicycle
        "https://images.unsplash.com/photo-1612544448445-b8232cff3b6c?w=400",  # Helicopter
        "https://images.unsplash.com/photo-1517649763962-0c623066013b?w=400",  # Scooter/cyclist
    ],
    "food": [
        "https://images.unsplash.com/photo-1565299624946-b28f40a0ae38?w=400",  # Pizza
        "https://images.unsplash.com/photo-1568901346375-23c9450c58cd?w=400",  # Burger
        "https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=400",  # Salad
        "https://images.unsplash.com/photo-1563379926898-05f4575a45d8?w=400",  # Pasta
        "https://images.unsplash.com/photo-1567620905732-2d1ec7ab7445?w=400",  # Pancakes
        "https://images.unsplash.com/photo-1551024601-bec78aea704b?w=400",  # Donut
        "https://images.unsplash.com/photo-1512621776951-a57141f2eefd?w=400",  # Healthy bowl
        "https://images.unsplash.com/photo-1540189549336-e6e99c3679fe?w=400",  # Food plate
        "https://images.unsplash.com/photo-1476224203421-9ac39bcb3327?w=400",  # Breakfast
        "https://images.unsplash.com/photo-1484723091739-30a097e8f929?w=400",  # French toast
    ],
    "architecture": [
        "https://images.unsplash.com/photo-1486325212027-8081e485255e?w=400",  # Modern building
        "https://images.unsplash.com/photo-1518780664697-55e3ad937233?w=400",  # House
        "https://images.unsplash.com/photo-1555881400-74d7acaacd8b?w=400",  # Church
        "https://images.unsplash.com/photo-1431576901776-e539bd916ba2?w=400",  # Skyscraper
        "https://images.unsplash.com/photo-1564013799919-ab600027ffc6?w=400",  # Modern house
        "https://images.unsplash.com/photo-1490644658840-3f2e3f8c5625?w=400",  # Bridge
        "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=400",  # City skyline
        "https://images.unsplash.com/photo-1512917774080-9991f1c4c750?w=400",  # Luxury home
        "https://images.unsplash.com/photo-1449157291145-7efd050a4d0e?w=400",  # Classical building
        "https://images.unsplash.com/photo-1520250497591-112f2f40a3f4?w=400",  # Hotel/resort
    ],
    "nature": [
        "https://images.unsplash.com/photo-1506744038136-46273834b3fb?w=400",  # Mountain lake
        "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=400",  # Forest
        "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=400",  # Beach
        "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=400",  # Mountains
        "https://images.unsplash.com/photo-1509316785289-025f5b846b35?w=400",  # Desert
        "https://images.unsplash.com/photo-1501854140801-50d01698950b?w=400",  # Green hills
        "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=400",  # Waterfall
        "https://images.unsplash.com/photo-1418065460487-3e41a6c84dc5?w=400",  # Misty forest
        "https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?w=400",  # Foggy mountains
        "https://images.unsplash.com/photo-1433086966358-54859d0ed716?w=400",  # Waterfall bridge
    ],
    "sports": [
        "https://images.unsplash.com/photo-1546519638-68e109498ffc?w=400",  # Basketball
        "https://images.unsplash.com/photo-1579952363873-27f3bade9f55?w=400",  # Soccer ball
        "https://images.unsplash.com/photo-1530549387789-4c1017266635?w=400",  # Swimming
        "https://images.unsplash.com/photo-1554068865-24cecd4e34b8?w=400",  # Tennis
        "https://images.unsplash.com/photo-1517649763962-0c623066013b?w=400",  # Cycling
        "https://images.unsplash.com/photo-1535131749006-b7f58c99034b?w=400",  # Golf
        "https://images.unsplash.com/photo-1552674605-db6ffd4facb5?w=400",  # Running
        "https://images.unsplash.com/photo-1571019614242-c5c5dee9f50b?w=400",  # Gym weights
        "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=400",  # Yoga
        "https://images.unsplash.com/photo-1461896836934-ffe607ba8211?w=400",  # Track running
    ],
    "technology": [
        "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=400",  # Laptop
        "https://images.unsplash.com/photo-1511707171634-5f897ff02aa9?w=400",  # Smartphone
        "https://images.unsplash.com/photo-1518770660439-4636190af475?w=400",  # Circuit board
        "https://images.unsplash.com/photo-1550745165-9bc0b252726f?w=400",  # Retro gaming
        "https://images.unsplash.com/photo-1593642632559-0c6d3fc62b89?w=400",  # Headphones
        "https://images.unsplash.com/photo-1526374965328-7f61d4dc18c5?w=400",  # Code matrix
        "https://images.unsplash.com/photo-1531297484001-80022131f5a1?w=400",  # Laptop work
        "https://images.unsplash.com/photo-1519389950473-47ba0277781c?w=400",  # Team laptops
        "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=400",  # Drone
        "https://images.unsplash.com/photo-1535303311164-664fc9ec6532?w=400",  # Phone in hand
    ],
    "instruments": [
        "https://images.unsplash.com/photo-1510915361894-db8b60106cb1?w=400",  # Guitar
        "https://images.unsplash.com/photo-1520523839897-bd0b52f945a0?w=400",  # Piano
        "https://images.unsplash.com/photo-1519892300165-cb5542fb47c7?w=400",  # Drums
        "https://images.unsplash.com/photo-1558098329-a11cff621064?w=400",  # Violin
        "https://images.unsplash.com/photo-1511192336575-5a79af67a629?w=400",  # Saxophone
        "https://images.unsplash.com/photo-1507838153414-b4b713384a76?w=400",  # Sheet music
        "https://images.unsplash.com/photo-1514119412350-e174d90d280e?w=400",  # Concert
        "https://images.unsplash.com/photo-1493225457124-a3eb161ffa5f?w=400",  # Microphone
        "https://images.unsplash.com/photo-1459749411175-04bf5292ceea?w=400",  # Concert lights
        "https://images.unsplash.com/photo-1598387993441-a364f854c3e1?w=400",  # Acoustic guitar
    ],
    "clothing": [
        "https://images.unsplash.com/photo-1489987707025-afc232f7ea0f?w=400",  # T-shirts rack
        "https://images.unsplash.com/photo-1434389677669-e08b4cac3105?w=400",  # Colorful clothes
        "https://images.unsplash.com/photo-1542272604-787c3835535d?w=400",  # Jeans
        "https://images.unsplash.com/photo-1558171813-4c088753af8f?w=400",  # Sneakers
        "https://images.unsplash.com/photo-1523381210434-271e8be1f52b?w=400",  # Clothes rack
        "https://images.unsplash.com/photo-1445205170230-053b83016050?w=400",  # Fashion
        "https://images.unsplash.com/photo-1490481651871-ab68de25d43d?w=400",  # Dress
        "https://images.unsplash.com/photo-1591047139829-d91aecb6caea?w=400",  # Jacket
        "https://images.unsplash.com/photo-1560243563-062bfc001d68?w=400",  # Clothing store
        "https://images.unsplash.com/photo-1467043237213-65f2da53396f?w=400",  # Sewing
    ],
    "space": [
        "https://images.unsplash.com/photo-1446776811953-b23d57bd21aa?w=400",  # Earth from space
        "https://images.unsplash.com/photo-1454789548928-9efd52dc4031?w=400",  # Astronaut
        "https://images.unsplash.com/photo-1462331940025-496dfbfc7564?w=400",  # Nebula
        "https://images.unsplash.com/photo-1516339901601-2e1b62dc0c45?w=400",  # Moon
        "https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=400",  # Earth night
        "https://images.unsplash.com/photo-1419242902214-272b3f66ee7a?w=400",  # Stars
        "https://images.unsplash.com/photo-1446776653964-20c1d3a81b06?w=400",  # Space station
        "https://images.unsplash.com/photo-1517976487492-5750f3195933?w=400",  # Galaxy
        "https://images.unsplash.com/photo-1614642264762-d0a3b8bf3700?w=400",  # Rocket
        "https://images.unsplash.com/photo-1507400492013-162706c8c05e?w=400",  # Milky way
    ],
}

# Prompts for each image (filename -> list of 6 prompts)
# Order: Very accurate, Moderately accurate, Somewhat accurate, 
#        Somewhat inaccurate, Moderately inaccurate, Very inaccurate (opposite)
# The order is the intended one. The prompts follow the URL labels, so for several
# photos they do not describe the photo; study/captions.csv has captions written
# from the photos.
IMAGE_PROMPTS = {
    # Animals
    "animals_img_0.png": [
        "a majestic lion with a golden mane in the wild",
        "a large wild cat in its natural habitat",
        "a carnivorous mammal",
        "a domesticated house pet",
        "a small rodent",
        "a colorful fish swimming underwater"
    ],
    "animals_img_1.png": [
        "a large grey elephant with big ears and tusks",
        "a huge wild animal in Africa",
        "a large mammal with thick skin",
        "a medium-sized farm animal",
        "a small household pet",
        "a tiny colorful insect"
    ],
    "animals_img_2.png": [
        "a cute fluffy hamster with round cheeks",
        "a small furry rodent pet",
        "a tiny mammal eating seeds",
        "a medium-sized cat",
        "a large farm animal",
        "a massive whale in the ocean"
    ],
    "animals_img_3.png": [
        "a cute domestic cat with beautiful eyes",
        "a furry feline pet lounging",
        "a small carnivorous mammal",
        "a loyal canine companion",
        "a wild jungle predator",
        "a robot machine with metal parts"
    ],
    "animals_img_4.png": [
        "a happy dog with a friendly expression",
        "a loyal canine pet",
        "a domestic four-legged animal",
        "a wild forest creature",
        "a flying bird in the sky",
        "a mechanical robot toy"
    ],
    "animals_img_5.png": [
        "a colorful tropical fish swimming in clear water",
        "an aquatic creature in an aquarium",
        "a marine animal with fins and scales",
        "a land-dwelling reptile",
        "a furry mammal on grass",
        "a car driving on a highway"
    ],
    "animals_img_6.png": [
        "a vibrant parrot with colorful feathers",
        "a tropical bird with bright plumage",
        "a feathered animal that can fly",
        "a small songbird on a branch",
        "a furry four-legged mammal",
        "a concrete building in a city"
    ],
    "animals_img_7.png": [
        "a zebra with distinctive black and white stripes",
        "a striped horse-like animal from Africa",
        "an equine grazing in the savanna",
        "a solid-colored horse",
        "a spotted leopard",
        "a blue ocean wave"
    ],
    "animals_img_8.png": [
        "a penguin standing on ice in Antarctica",
        "a flightless bird in cold climate",
        "a black and white aquatic bird",
        "a tropical bird in a rainforest",
        "a flying eagle in the mountains",
        "a hot desert landscape with sand dunes"
    ],
    "animals_img_9.png": [
        "a green sea turtle swimming gracefully",
        "a reptile with a shell in the ocean",
        "a slow-moving shelled creature",
        "a fast-running land animal",
        "a flying insect with wings",
        "a tall skyscraper in Manhattan"
    ],
    
    # Vehicles
    "vehicles_img_0.png": [
        "a classic vintage car with shiny chrome details",
        "an old-fashioned automobile",
        "a four-wheeled motor vehicle",
        "a modern electric car",
        "a two-wheeled bicycle",
        "a fresh salad on a plate"
    ],
    "vehicles_img_1.png": [
        "a powerful motorcycle on the road",
        "a two-wheeled motorized vehicle",
        "a fast transportation machine",
        "a four-door sedan car",
        "a large cargo ship",
        "a bouquet of fresh flowers"
    ],
    "vehicles_img_2.png": [
        "a large public transit bus",
        "a multi-passenger ground vehicle",
        "a wheeled transportation",
        "a small compact car",
        "a single-person bicycle",
        "a slice of pepperoni pizza"
    ],
    "vehicles_img_3.png": [
        "a passenger train on railway tracks",
        "a rail transport vehicle",
        "a long vehicle on tracks",
        "a road vehicle with tires",
        "a flying aircraft",
        "a fluffy white cat"
    ],
    "vehicles_img_4.png": [
        "a boat sailing on calm waters",
        "a watercraft floating on the sea",
        "a marine vessel for transportation",
        "a land vehicle on roads",
        "an aircraft in the sky",
        "a dense forest with tall trees"
    ],
    "vehicles_img_5.png": [
        "a commercial airplane flying in the sky",
        "a large aircraft with wings",
        "a flying machine for passengers",
        "a ground vehicle on roads",
        "a submarine underwater",
        "a cozy bedroom with a bed"
    ],
    "vehicles_img_6.png": [
        "a heavy-duty pickup truck",
        "a large cargo vehicle for hauling",
        "a four-wheeled motor vehicle",
        "a small electric scooter",
        "a sailing boat on water",
        "a stack of old books"
    ],
    "vehicles_img_7.png": [
        "a bicycle with pedals and handlebars",
        "a two-wheeled human-powered vehicle",
        "a simple transportation device",
        "a motorized motorcycle",
        "a large commercial jet",
        "a cup of hot coffee"
    ],
    "vehicles_img_8.png": [
        "a helicopter with spinning rotors",
        "a rotary-wing aircraft hovering",
        "a flying machine that can hover",
        "a fixed-wing airplane",
        "a ground vehicle with wheels",
        "a sandy beach with palm trees"
    ],
    "vehicles_img_9.png": [
        "a cyclist riding a racing bicycle",
        "a person on a two-wheeled vehicle",
        "an athlete in a cycling competition",
        "a driver in a race car",
        "a pilot in an airplane cockpit",
        "a sleeping kitten on a pillow"
    ],
    
    # Food
    "food_img_0.png": [
        "a delicious pizza with melted cheese and toppings",
        "an Italian flatbread dish",
        "a baked food with cheese",
        "an Asian noodle soup",
        "a fresh fruit salad",
        "a running sports car"
    ],
    "food_img_1.png": [
        "a juicy hamburger with lettuce and tomato",
        "a beef sandwich with toppings",
        "a fast food meal",
        "a healthy green salad",
        "a bowl of rice",
        "a flying airplane"
    ],
    "food_img_2.png": [
        "a fresh healthy salad with vegetables",
        "a bowl of mixed greens",
        "a nutritious vegetable dish",
        "a greasy fried chicken",
        "a chocolate dessert cake",
        "a laptop computer on desk"
    ],
    "food_img_3.png": [
        "a plate of pasta with tomato sauce",
        "Italian noodles with marinara",
        "a carbohydrate-rich meal",
        "a grilled steak dinner",
        "a fruit smoothie drink",
        "a mountain landscape view"
    ],
    "food_img_4.png": [
        "a stack of fluffy pancakes with syrup",
        "a breakfast dish with maple syrup",
        "a sweet morning meal",
        "a savory dinner steak",
        "a bowl of spicy soup",
        "a snowy winter scene"
    ],
    "food_img_5.png": [
        "a glazed donut with colorful sprinkles",
        "a sweet fried pastry",
        "a sugary breakfast treat",
        "a healthy vegetable wrap",
        "a grilled fish fillet",
        "an electric guitar"
    ],
    "food_img_6.png": [
        "a healthy bowl with vegetables and grains",
        "a nutritious balanced meal",
        "a colorful food arrangement",
        "a greasy fast food burger",
        "a sugary chocolate cake",
        "a pair of running shoes"
    ],
    "food_img_7.png": [
        "a beautifully plated gourmet dish",
        "an artistically arranged meal",
        "a colorful food presentation",
        "a simple plain sandwich",
        "a can of soda drink",
        "a barking dog"
    ],
    "food_img_8.png": [
        "a breakfast plate with eggs and bacon",
        "a morning meal with protein",
        "a traditional American breakfast",
        "a light dinner salad",
        "an exotic Asian cuisine",
        "a musical concert stage"
    ],
    "food_img_9.png": [
        "french toast with berries and powdered sugar",
        "a sweet breakfast bread dish",
        "a brunch meal with fruit",
        "a spicy Indian curry",
        "a cold ice cream cone",
        "a basketball game"
    ],
    
    # Architecture
    "architecture_img_0.png": [
        "a modern glass office building",
        "a contemporary architectural structure",
        "a tall building in a city",
        "an old wooden cabin",
        "a natural rock formation",
        "a swimming dolphin"
    ],
    "architecture_img_1.png": [
        "a cozy residential house with a garden",
        "a suburban family home",
        "a dwelling with a roof",
        "a tall skyscraper",
        "an industrial factory",
        "a tropical fruit"
    ],
    "architecture_img_2.png": [
        "a historic church with steeple",
        "a religious building with spire",
        "an old stone structure",
        "a modern shopping mall",
        "a sports stadium",
        "a cute puppy"
    ],
    "architecture_img_3.png": [
        "a tall glass skyscraper reaching the sky",
        "a modern high-rise tower",
        "a very tall urban building",
        "a small country cottage",
        "a wooden beach hut",
        "a bowl of spaghetti"
    ],
    "architecture_img_4.png": [
        "a modern luxury house with pool",
        "a contemporary residential home",
        "an expensive private dwelling",
        "an old abandoned warehouse",
        "a medieval castle",
        "a racing motorcycle"
    ],
    "architecture_img_5.png": [
        "a suspension bridge spanning a river",
        "an engineering structure connecting lands",
        "a transportation infrastructure",
        "a residential apartment building",
        "a shopping center",
        "a plate of sushi"
    ],
    "architecture_img_6.png": [
        "a city skyline with multiple skyscrapers",
        "an urban downtown panorama",
        "a metropolitan cityscape view",
        "a rural countryside farm",
        "an empty desert landscape",
        "a cute kitten playing"
    ],
    "architecture_img_7.png": [
        "a luxurious mansion with elegant design",
        "an upscale residential property",
        "a large expensive home",
        "a small studio apartment",
        "a camping tent in woods",
        "a pizza delivery"
    ],
    "architecture_img_8.png": [
        "a classical building with columns",
        "a neoclassical architectural structure",
        "a historic government building",
        "a futuristic glass tower",
        "a wooden log cabin",
        "an ocean sunset"
    ],
    "architecture_img_9.png": [
        "a resort hotel with palm trees",
        "a vacation destination building",
        "a hospitality establishment",
        "an industrial power plant",
        "a prison facility",
        "a roaring lion"
    ],
    
    # Nature
    "nature_img_0.png": [
        "a serene mountain lake with reflection",
        "a peaceful body of water in mountains",
        "a natural water landscape",
        "a busy urban street",
        "an industrial factory area",
        "a smartphone screen"
    ],
    "nature_img_1.png": [
        "a lush green forest with sunlight",
        "a dense woodland area",
        "a natural area with many trees",
        "a dry sandy desert",
        "a concrete parking lot",
        "a plate of french fries"
    ],
    "nature_img_2.png": [
        "a tropical beach with clear blue water",
        "a sandy shoreline by the ocean",
        "a coastal vacation destination",
        "a snowy mountain peak",
        "a dense jungle forest",
        "a computer keyboard"
    ],
    "nature_img_3.png": [
        "a majestic mountain range with peaks",
        "a scenic alpine landscape",
        "a high elevation natural view",
        "a flat prairie grassland",
        "an underground cave system",
        "a birthday cake with candles"
    ],
    "nature_img_4.png": [
        "a vast desert with sand dunes",
        "an arid landscape with minimal vegetation",
        "a dry hot climate region",
        "a rainy tropical forest",
        "a frozen arctic tundra",
        "a pet hamster in cage"
    ],
    "nature_img_5.png": [
        "rolling green hills under blue sky",
        "a pastoral countryside landscape",
        "a grassy meadow area",
        "a rocky mountain terrain",
        "an urban city block",
        "a grand piano"
    ],
    "nature_img_6.png": [
        "a powerful waterfall cascading down rocks",
        "a rushing water feature in nature",
        "a natural water formation",
        "a still quiet pond",
        "a dry cracked riverbed",
        "a sports car"
    ],
    "nature_img_7.png": [
        "a misty foggy forest with tall trees",
        "an atmospheric woodland scene",
        "a mysterious natural setting",
        "a clear sunny beach",
        "a bright desert midday",
        "a chocolate milkshake"
    ],
    "nature_img_8.png": [
        "foggy mountains with dramatic clouds",
        "a misty mountain landscape",
        "an atmospheric high elevation view",
        "a clear tropical island",
        "an urban city at night",
        "a sleeping cat"
    ],
    "nature_img_9.png": [
        "a waterfall near a stone bridge in forest",
        "a scenic natural water feature",
        "a picturesque outdoor location",
        "a modern city highway",
        "an indoor shopping mall",
        "a tennis racket"
    ],
    
    # Sports
    "sports_img_0.png": [
        "a basketball on a wooden court",
        "an orange sports ball for hoops",
        "athletic equipment for team sports",
        "a soccer ball on grass",
        "a golf club and ball",
        "a slice of birthday cake"
    ],
    "sports_img_1.png": [
        "a black and white soccer ball on grass",
        "a football for the beautiful game",
        "a spherical ball for team sports",
        "a basketball in a gym",
        "a tennis ball and racket",
        "a laptop computer"
    ],
    "sports_img_2.png": [
        "a swimmer doing laps in a pool",
        "an athlete swimming in water",
        "aquatic sports activity",
        "a runner on a track",
        "a cyclist on a mountain",
        "a delicious hamburger"
    ],
    "sports_img_3.png": [
        "a tennis player hitting the ball",
        "a racket sport athlete in action",
        "a person playing court sports",
        "a football player tackling",
        "a golfer on the green",
        "a cute sleeping puppy"
    ],
    "sports_img_4.png": [
        "a cyclist racing on a road bike",
        "a person riding a bicycle fast",
        "an endurance sports athlete",
        "a swimmer in a pool",
        "a weightlifter in gym",
        "a grand piano"
    ],
    "sports_img_5.png": [
        "a golfer swinging a club on green",
        "a person playing golf",
        "a precision sport athlete",
        "a basketball player dunking",
        "a boxer in the ring",
        "a bowl of cereal"
    ],
    "sports_img_6.png": [
        "a runner jogging on a trail",
        "an athlete doing cardio exercise",
        "a person running outdoors",
        "a swimmer in water",
        "a weightlifter with barbell",
        "a house with garden"
    ],
    "sports_img_7.png": [
        "gym weights and dumbbells for training",
        "fitness equipment for strength",
        "exercise tools for building muscle",
        "a soccer field with goals",
        "a swimming pool",
        "a cat napping"
    ],
    "sports_img_8.png": [
        "a person doing yoga poses",
        "a flexible athlete stretching",
        "a mindful exercise practice",
        "an intense boxing match",
        "a fast sprinting race",
        "a hot cup of coffee"
    ],
    "sports_img_9.png": [
        "athletes running on a track",
        "sprinters in a race competition",
        "track and field athletes",
        "swimmers in pool lanes",
        "hockey players on ice",
        "a fresh pizza"
    ],
    
    # Technology
    "technology_img_0.png": [
        "a laptop computer on a desk",
        "a portable personal computer",
        "an electronic computing device",
        "a vintage typewriter",
        "a paper notebook",
        "a tropical beach sunset"
    ],
    "technology_img_1.png": [
        "a modern smartphone with touchscreen",
        "a mobile communication device",
        "a handheld electronic gadget",
        "an old rotary telephone",
        "a handwritten letter",
        "a grazing cow in field"
    ],
    "technology_img_2.png": [
        "a green circuit board with electronic components",
        "computer hardware with microchips",
        "electronic circuitry and processors",
        "a mechanical watch",
        "a wooden abacus",
        "a fluffy rabbit"
    ],
    "technology_img_3.png": [
        "a retro gaming console and controller",
        "vintage video game equipment",
        "electronic entertainment system",
        "a modern VR headset",
        "a board game with pieces",
        "a mountain landscape"
    ],
    "technology_img_4.png": [
        "wireless headphones for audio",
        "personal audio listening device",
        "electronic music equipment",
        "a vinyl record player",
        "acoustic musical instruments",
        "a swimming fish"
    ],
    "technology_img_5.png": [
        "digital code and matrix on screen",
        "computer programming visualization",
        "software and data representation",
        "handwritten notes on paper",
        "a printed photograph",
        "a fresh salad bowl"
    ],
    "technology_img_6.png": [
        "a sleek laptop on a modern desk",
        "a work computer setup",
        "a digital workspace station",
        "an old manual typewriter",
        "pen and paper notes",
        "a beautiful flower garden"
    ],
    "technology_img_7.png": [
        "multiple laptops in a meeting",
        "team working on computers",
        "collaborative digital workspace",
        "people reading physical books",
        "a board meeting with papers",
        "a roaring waterfall"
    ],
    "technology_img_8.png": [
        "a flying drone with camera",
        "an unmanned aerial vehicle",
        "remote controlled flying device",
        "a kite flying in wind",
        "a paper airplane",
        "a grilled steak dinner"
    ],
    "technology_img_9.png": [
        "a hand holding a smartphone",
        "a person using mobile device",
        "mobile technology in use",
        "a hand holding a book",
        "writing with a pen",
        "a sleeping kitten"
    ],
    
    # Instruments
    "instruments_img_0.png": [
        "an electric guitar with shiny finish",
        "a stringed musical instrument",
        "a rock music guitar",
        "a classical piano keyboard",
        "a brass trumpet",
        "a pepperoni pizza"
    ],
    "instruments_img_1.png": [
        "a grand piano with black and white keys",
        "a keyboard musical instrument",
        "a classical concert piano",
        "a drum set",
        "a wind instrument flute",
        "a race car"
    ],
    "instruments_img_2.png": [
        "a drum set with cymbals and snare",
        "percussion instruments for music",
        "a rhythmic musical equipment",
        "a string violin",
        "a brass saxophone",
        "a cute hamster"
    ],
    "instruments_img_3.png": [
        "a violin with bow",
        "a classical stringed instrument",
        "an orchestral music instrument",
        "an electric bass guitar",
        "a set of drums",
        "a hamburger meal"
    ],
    "instruments_img_4.png": [
        "a golden saxophone",
        "a brass woodwind instrument",
        "a jazz music horn",
        "a classical violin",
        "a grand piano",
        "a soccer ball"
    ],
    "instruments_img_5.png": [
        "sheet music with musical notes",
        "written musical notation",
        "a musical score on paper",
        "a blank notebook",
        "a computer screen",
        "a tropical beach"
    ],
    "instruments_img_6.png": [
        "a live concert performance on stage",
        "musicians playing to audience",
        "a music show with lights",
        "an empty concert hall",
        "a quiet library",
        "a sleeping dog"
    ],
    "instruments_img_7.png": [
        "a professional microphone for singing",
        "an audio recording device",
        "a vocal performance equipment",
        "a camera for photography",
        "a telescope for stargazing",
        "a bowl of salad"
    ],
    "instruments_img_8.png": [
        "concert stage with colorful lights",
        "a live music performance venue",
        "an entertainment event setting",
        "a quiet art museum",
        "an office workspace",
        "a flying bird"
    ],
    "instruments_img_9.png": [
        "an acoustic guitar made of wood",
        "a folk music stringed instrument",
        "a portable guitar for playing",
        "an electronic synthesizer",
        "a set of bongo drums",
        "a glass of orange juice"
    ],
    
    # Clothing
    "clothing_img_0.png": [
        "a rack of colorful t-shirts",
        "casual clothing on hangers",
        "fabric garments for wearing",
        "formal business suits",
        "athletic sports gear",
        "a slice of cake"
    ],
    "clothing_img_1.png": [
        "colorful clothes hanging on a rack",
        "various garments on display",
        "fabric items for fashion",
        "leather accessories",
        "footwear shoes",
        "a mountain view"
    ],
    "clothing_img_2.png": [
        "blue denim jeans pants",
        "casual leg wear clothing",
        "cotton trousers for everyday",
        "formal dress pants",
        "athletic shorts",
        "a laptop computer"
    ],
    "clothing_img_3.png": [
        "fashionable sneakers shoes",
        "athletic footwear for sports",
        "comfortable walking shoes",
        "formal dress shoes",
        "winter snow boots",
        "a plate of pasta"
    ],
    "clothing_img_4.png": [
        "a clothes rack in a store",
        "retail fashion display",
        "garments for sale",
        "a food market stall",
        "an electronics store",
        "a cute puppy"
    ],
    "clothing_img_5.png": [
        "a fashion model on runway",
        "a person wearing designer clothes",
        "high fashion photography",
        "casual everyday outfit",
        "workout gym clothes",
        "a tropical fish"
    ],
    "clothing_img_6.png": [
        "an elegant dress on a mannequin",
        "formal feminine attire",
        "a beautiful gown",
        "casual jeans outfit",
        "athletic sportswear",
        "a hamburger"
    ],
    "clothing_img_7.png": [
        "a stylish jacket or coat",
        "outerwear clothing item",
        "a warm winter garment",
        "a summer swimsuit",
        "exercise yoga pants",
        "a piano keyboard"
    ],
    "clothing_img_8.png": [
        "inside a clothing retail store",
        "a fashion boutique interior",
        "a shopping destination for clothes",
        "a grocery supermarket",
        "an electronics store",
        "a forest trail"
    ],
    "clothing_img_9.png": [
        "fabric and sewing materials",
        "textile crafting supplies",
        "materials for making clothes",
        "finished ready garments",
        "leather shoe making",
        "a swimming pool"
    ],
    
    # Space
    "space_img_0.png": [
        "planet Earth viewed from space",
        "our blue planet from orbit",
        "a celestial body with oceans",
        "the moon surface",
        "a distant galaxy",
        "a cup of coffee"
    ],
    "space_img_1.png": [
        "an astronaut in a space suit",
        "a space explorer in orbit",
        "a person in space gear",
        "a deep sea diver",
        "a mountain climber",
        "a slice of pizza"
    ],
    "space_img_2.png": [
        "a colorful nebula in deep space",
        "cosmic gas clouds with stars",
        "an astronomical phenomenon",
        "a clear blue sky",
        "an ocean sunset",
        "a running dog"
    ],
    "space_img_3.png": [
        "the moon with craters visible",
        "Earth's natural satellite",
        "a lunar surface view",
        "the sun at sunset",
        "a planet with rings",
        "a chocolate cake"
    ],
    "space_img_4.png": [
        "Earth at night with city lights",
        "our planet illuminated from space",
        "nighttime view from orbit",
        "a sunny daytime landscape",
        "a dark cave interior",
        "a basketball game"
    ],
    "space_img_5.png": [
        "a starry night sky full of stars",
        "the cosmos with many stars",
        "a clear view of the universe",
        "a cloudy overcast sky",
        "a bright sunny day",
        "a plate of spaghetti"
    ],
    "space_img_6.png": [
        "the International Space Station",
        "a spacecraft orbiting Earth",
        "a human-made structure in space",
        "an airplane in flight",
        "a ship on the ocean",
        "a sleeping cat"
    ],
    "space_img_7.png": [
        "a spiral galaxy with billions of stars",
        "a cosmic star formation",
        "an astronomical deep space view",
        "a weather pattern on Earth",
        "a hurricane from above",
        "a tennis match"
    ],
    "space_img_8.png": [
        "a rocket launching into space",
        "a spacecraft during liftoff",
        "a space vehicle ascending",
        "an airplane taking off",
        "a hot air balloon rising",
        "a delicious burger"
    ],
    "space_img_9.png": [
        "the Milky Way galaxy stretching across sky",
        "our home galaxy visible at night",
        "a band of stars across the heavens",
        "a single bright star",
        "a cloudy night sky",
        "a house with garden"
    ],
}

# Brief textual descriptions for each image
# Used for CSV output and console printout to help interpret results
# Like the prompts, they follow the URL labels and do not match several photos.
IMAGE_DESCRIPTIONS = {
    # Animals
    "animals_img_0.png": "A majestic male lion with a full golden mane resting in the African savanna",
    "animals_img_1.png": "A large African elephant with prominent ears and tusks in its natural habitat",
    "animals_img_2.png": "A cute fluffy hamster with round cheeks and small paws",
    "animals_img_3.png": "A domestic cat with striking eyes looking directly at the camera",
    "animals_img_4.png": "A happy golden retriever dog with a friendly, joyful expression",
    "animals_img_5.png": "A colorful tropical fish with vibrant scales swimming in clear water",
    "animals_img_6.png": "A vibrant parrot with bright red, blue, and green feathers",
    "animals_img_7.png": "A zebra with distinctive black and white stripes standing in grassland",
    "animals_img_8.png": "A penguin standing upright on rocky terrain near water",
    "animals_img_9.png": "A green sea turtle swimming gracefully through ocean waters",
    
    # Vehicles
    "vehicles_img_0.png": "A classic vintage muscle car with shiny chrome details and red paint",
    "vehicles_img_1.png": "A powerful motorcycle parked on a road with sleek design",
    "vehicles_img_2.png": "A large public transit bus in urban setting",
    "vehicles_img_3.png": "A passenger train traveling along railway tracks through countryside",
    "vehicles_img_4.png": "A sailboat with white sails on calm blue waters",
    "vehicles_img_5.png": "A commercial airplane flying high in the sky with clouds",
    "vehicles_img_6.png": "A large pickup truck with rugged design for hauling",
    "vehicles_img_7.png": "A road bicycle with drop handlebars and thin tires",
    "vehicles_img_8.png": "A helicopter with spinning rotors in flight",
    "vehicles_img_9.png": "A cyclist in racing gear riding a road bike at high speed",
    
    # Food
    "food_img_0.png": "A freshly baked pizza with melted cheese, pepperoni, and toppings",
    "food_img_1.png": "A juicy hamburger with lettuce, tomato, cheese, and sesame bun",
    "food_img_2.png": "A fresh healthy salad bowl with mixed greens and colorful vegetables",
    "food_img_3.png": "A plate of Italian pasta with rich tomato sauce and herbs",
    "food_img_4.png": "A stack of fluffy pancakes topped with syrup and berries",
    "food_img_5.png": "A glazed donut with colorful sprinkles on top",
    "food_img_6.png": "A healthy grain bowl with vegetables, greens, and nutritious toppings",
    "food_img_7.png": "A beautifully plated gourmet dish with artistic food presentation",
    "food_img_8.png": "A breakfast plate with eggs, toast, and colorful vegetables",
    "food_img_9.png": "French toast topped with fresh berries and powdered sugar",
    
    # Architecture
    "architecture_img_0.png": "A modern glass office building with geometric architecture",
    "architecture_img_1.png": "A cozy suburban house with a front yard garden",
    "architecture_img_2.png": "A historic building with classical architectural details",
    "architecture_img_3.png": "A tall glass skyscraper reaching into the sky in an urban setting",
    "architecture_img_4.png": "A modern luxury home with contemporary design and pool",
    "architecture_img_5.png": "A large suspension bridge spanning across a body of water",
    "architecture_img_6.png": "A city skyline with multiple skyscrapers at dusk",
    "architecture_img_7.png": "A luxurious mansion with elegant architectural design",
    "architecture_img_8.png": "A neoclassical building with columns and grand facade",
    "architecture_img_9.png": "A tropical resort hotel surrounded by palm trees",
    
    # Nature
    "nature_img_0.png": "A serene mountain lake reflecting snow-capped peaks and blue sky",
    "nature_img_1.png": "A lush green forest with sunlight filtering through tall trees",
    "nature_img_2.png": "A tropical beach with white sand and crystal clear turquoise water",
    "nature_img_3.png": "A majestic mountain range with dramatic peaks and valleys",
    "nature_img_4.png": "A vast desert landscape with rolling sand dunes under clear sky",
    "nature_img_5.png": "Rolling green hills under a bright blue sky with clouds",
    "nature_img_6.png": "A powerful waterfall cascading down rocky cliffs into a pool",
    "nature_img_7.png": "A misty foggy forest with tall evergreen trees",
    "nature_img_8.png": "Foggy mountains with dramatic cloud formations at sunrise",
    "nature_img_9.png": "A scenic waterfall near a stone bridge in a forest setting",
    
    # Sports
    "sports_img_0.png": "A basketball on a wooden court with hoop in background",
    "sports_img_1.png": "A black and white soccer ball on green grass field",
    "sports_img_2.png": "A swimmer doing freestyle laps in a swimming pool",
    "sports_img_3.png": "A tennis player mid-swing hitting a tennis ball",
    "sports_img_4.png": "A professional cyclist racing on a road bike",
    "sports_img_5.png": "A golfer swinging a club on a green golf course",
    "sports_img_6.png": "A runner jogging on a trail in athletic gear",
    "sports_img_7.png": "Gym weights and dumbbells on a rack in fitness center",
    "sports_img_8.png": "A person practicing yoga in a peaceful stretching pose",
    "sports_img_9.png": "Athletes sprinting on a track during a race competition",
    
    # Technology
    "technology_img_0.png": "A laptop computer open on a desk in a workspace",
    "technology_img_1.png": "A modern smartphone with touchscreen display",
    "technology_img_2.png": "A green circuit board with electronic components and microchips",
    "technology_img_3.png": "A retro gaming console with controllers from vintage era",
    "technology_img_4.png": "Wireless over-ear headphones for audio listening",
    "technology_img_5.png": "Digital code and matrix visualization on a computer screen",
    "technology_img_6.png": "A sleek laptop on a modern minimalist desk setup",
    "technology_img_7.png": "Multiple people working on laptops in a collaborative meeting",
    "technology_img_8.png": "A flying drone with camera hovering in the air",
    "technology_img_9.png": "A hand holding a smartphone showing the screen",
    
    # Instruments
    "instruments_img_0.png": "An electric guitar with shiny finish and pickup details",
    "instruments_img_1.png": "A grand piano with black and white keys in concert setting",
    "instruments_img_2.png": "A drum set with cymbals, snare, and bass drum",
    "instruments_img_3.png": "A violin with bow resting on wooden surface",
    "instruments_img_4.png": "A golden brass saxophone musical instrument",
    "instruments_img_5.png": "Sheet music with musical notes on paper stand",
    "instruments_img_6.png": "A live concert performance with musicians on stage",
    "instruments_img_7.png": "A professional studio microphone for vocal recording",
    "instruments_img_8.png": "A concert stage with colorful lights and sound equipment",
    "instruments_img_9.png": "An acoustic guitar with wooden body and strings",
    
    # Clothing
    "clothing_img_0.png": "A rack of colorful t-shirts hanging on display",
    "clothing_img_1.png": "Various colorful clothes and fabric items on hangers",
    "clothing_img_2.png": "Blue denim jeans folded or displayed",
    "clothing_img_3.png": "Fashionable sneakers or athletic shoes",
    "clothing_img_4.png": "A retail clothes rack in a fashion store",
    "clothing_img_5.png": "A person modeling designer fashion clothing",
    "clothing_img_6.png": "An elegant dress on display or mannequin",
    "clothing_img_7.png": "A stylish jacket or coat outerwear",
    "clothing_img_8.png": "Interior of a clothing retail boutique store",
    "clothing_img_9.png": "Fabric and sewing materials for clothing creation",
    
    # Space
    "space_img_0.png": "Planet Earth viewed from space showing blue oceans and white clouds",
    "space_img_1.png": "An astronaut in a white space suit floating in orbit",
    "space_img_2.png": "A colorful nebula with cosmic gas clouds and bright stars",
    "space_img_3.png": "The moon with visible craters on its surface",
    "space_img_4.png": "Earth at night showing city lights from space",
    "space_img_5.png": "A starry night sky filled with thousands of stars",
    "space_img_6.png": "The International Space Station orbiting Earth",
    "space_img_7.png": "A spiral galaxy with swirling arms of stars",
    "space_img_8.png": "A rocket launching into space with flames and smoke",
    "space_img_9.png": "The Milky Way galaxy stretching across a dark night sky",
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

class DualOutput:
    """Class to write to both console and file simultaneously."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()
    
    def isatty(self):
        """Return False since we're writing to file as well."""
        return False


def print_separator(char='=', length=70):
    """Print a separator line."""
    print(char * length)


def print_section(title):
    """Print a section header."""
    print()
    print_separator('-')
    print(f"  {title}")
    print_separator('-')


def sha256_of(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_photo_checksums():
    """Compare the photos in HW6_images/ with the SHA-256 sums in study/photos.csv."""
    print_section("CHECKING PHOTOS AGAINST THE MANIFEST")
    if not os.path.exists(PHOTO_MANIFEST):
        print(f"  No manifest at {PHOTO_MANIFEST}; skipped.")
        return
    matched, changed, missing = 0, [], []
    with open(PHOTO_MANIFEST, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            path = os.path.join(IMAGES_DIR, row['file'])
            if not os.path.exists(path):
                missing.append(row['file'])
            elif sha256_of(path) == row['sha256']:
                matched += 1
            else:
                changed.append(row['file'])
    print(f"  {matched} photos match the manifest, {len(changed)} differ, {len(missing)} are missing.")
    for name in changed:
        print(f"    differs: {name}")
    for name in missing:
        print(f"    missing: {name}")


def print_environment(clip, processor):
    """Print the package versions, checkpoint revision, and preprocessing in use."""
    print(f"  Python {platform.python_version()}, torch {torch.__version__}, "
          f"transformers {transformers.__version__}, Pillow {PIL.__version__}, numpy {numpy.__version__}")
    print(f"  Checkpoint: {MODEL_NAME} at revision {MODEL_REVISION}")
    print(f"  Image processor: {type(processor.image_processor).__name__}; "
          f"logit scale {float(clip.logit_scale.exp()):.4f}")


def download_image(url, save_path, timeout=30):
    """Download an image from URL and save it to the specified path."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=timeout, stream=True)
        response.raise_for_status()
        
        # Open image and convert to RGB (in case of RGBA)
        img = Image.open(BytesIO(response.content))
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')
        
        # Save as PNG
        img.save(save_path, 'PNG')
        return True
    except Exception as e:
        print(f"    [ERROR] Failed to download: {e}")
        return False


def download_all_images():
    """Download all images for all categories."""
    print_section("DOWNLOADING IMAGES")
    print(f"  Total categories: {len(CATEGORIES)}")
    print(f"  Images per category: 10")
    print(f"  Total images to download: 100")
    print()
    
    successful = 0
    failed = 0
    
    for cat_idx, category in enumerate(CATEGORIES):
        print(f"\n  [{cat_idx + 1}/{len(CATEGORIES)}] Category: {category.upper()}")
        print_separator('-', 50)
        
        category_dir = os.path.join(IMAGES_DIR, f"{category}_images")
        os.makedirs(category_dir, exist_ok=True)
        
        urls = IMAGE_URLS.get(category, [])
        for img_idx, url in enumerate(urls):
            filename = f"{category}_img_{img_idx}.png"
            filepath = os.path.join(category_dir, filename)
            
            print(f"    [{img_idx + 1}/10] Downloading {filename}...", end=" ")
            
            if os.path.exists(filepath):
                print("[SKIPPED - Already exists]")
                successful += 1
            elif download_image(url, filepath):
                print("[SUCCESS]")
                successful += 1
            else:
                print("[FAILED]")
                failed += 1
    
    print()
    print_separator('=')
    print(f"  Download Summary: {successful} successful, {failed} failed")
    print_separator('=')
    
    return successful, failed


def save_prompts_to_json():
    """Save all image prompts to a JSON file."""
    print_section("SAVING PROMPTS TO JSON")
    
    text = json.dumps(IMAGE_PROMPTS, indent=2)
    if os.path.exists(PROMPTS_FILE):
        with open(PROMPTS_FILE, 'r', encoding='utf-8') as f:
            if f.read() == text:
                print(f"  {PROMPTS_FILE} already holds these {len(IMAGE_PROMPTS)} image prompts; left unchanged.")
                return
    with open(PROMPTS_FILE, 'w', encoding='utf-8') as f:
        f.write(text)
    
    print(f"  Saved {len(IMAGE_PROMPTS)} image prompts to:")
    print(f"  {PROMPTS_FILE}")
    print(f"  Each image has 6 prompts of varying accuracy.")


def load_prompts_from_json():
    """Load image prompts from JSON file."""
    if os.path.exists(PROMPTS_FILE):
        with open(PROMPTS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return IMAGE_PROMPTS


# ============================================================================
# MAIN CLIP CLASSIFICATION FUNCTION
# ============================================================================

def run_clip_classification():
    """Run CLIP classification on all 100 images."""
    
    print_section("LOADING CLIP MODEL")
    print(f"  Model: {MODEL_NAME}")
    print("  Loading model and processor...")
    
    clip = CLIPModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    # The PIL-based image processor; the torchvision-based fast processor that
    # transformers 5 picks when torchvision is installed shifts probabilities by up to 0.01.
    processor = CLIPProcessor.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_fast=False)
    clip.eval()
    
    print("  [SUCCESS] Model loaded successfully!")
    print_environment(clip, processor)
    
    # Load prompts
    prompts_dict = load_prompts_from_json()
    
    # Initialize CSV file
    print_section("INITIALIZING RESULTS CSV")
    csv_headers = [
        "Img Category", "Img Idx", "Img Desc", "Img Filename",
        "Prompt 1", "Prompt 2", "Prompt 3", 
        "Prompt 4", "Prompt 5", "Prompt 6",
        "Probabilities"
    ]
    
    with open(RESULTS_CSV, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_headers)
    
    print(f"  Created: {RESULTS_CSV}")
    print(f"  Headers: {csv_headers}")
    
    # Process all images
    print_section("RUNNING CLIP CLASSIFICATION ON ALL IMAGES")
    print(f"  Processing 100 images across 10 categories...")
    print()
    
    total_processed = 0
    total_errors = 0
    all_results = []
    
    for cat_idx, category in enumerate(CATEGORIES):
        print(f"\n  {'='*60}")
        print(f"  CATEGORY [{cat_idx + 1}/{len(CATEGORIES)}]: {category.upper()}")
        print(f"  {'='*60}")
        
        category_dir = os.path.join(IMAGES_DIR, f"{category}_images")
        
        for img_idx in range(10):
            filename = f"{category}_img_{img_idx}.png"
            filepath = os.path.join(category_dir, filename)
            
            print(f"\n    Image [{img_idx + 1}/10]: {filename}")
            print(f"    {'-'*50}")
            
            # Get and print image description
            img_description = IMAGE_DESCRIPTIONS.get(filename, "No description available")
            print(f"    Description: {img_description}")
            print()
            
            # Check if image exists
            if not os.path.exists(filepath):
                print(f"    [ERROR] Image not found: {filepath}")
                total_errors += 1
                continue
            
            # Check if prompts exist
            if filename not in prompts_dict:
                print(f"    [ERROR] No prompts found for: {filename}")
                total_errors += 1
                continue
            
            prompts = prompts_dict[filename]
            
            try:
                # Load and process image
                image = Image.open(filepath)
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                # Process with CLIP
                inputs = processor(
                    text=prompts, 
                    images=image, 
                    return_tensors="pt", 
                    padding=True
                )
                
                with torch.no_grad():
                    outputs = clip(**inputs)
                logits_per_image = outputs.logits_per_image
                probabilities = logits_per_image.softmax(dim=1)
                prob_list = probabilities[0].detach().tolist()
                
                # Print results
                print(f"    Prompts and Probabilities:")
                sorted_results = sorted(zip(prob_list, prompts), reverse=True)
                for prob, prompt in sorted_results:
                    print(f"      {100*prob:5.1f}%: {prompt}")
                
                # Save to CSV
                with open(RESULTS_CSV, 'a', newline='', encoding='utf-8') as csvfile:
                    writer = csv.writer(csvfile)
                    row = [
                        category, img_idx, img_description, filename,
                        prompts[0], prompts[1], prompts[2],
                        prompts[3], prompts[4], prompts[5],
                        str(prob_list)
                    ]
                    writer.writerow(row)
                
                # Store result for summary
                all_results.append({
                    'category': category,
                    'idx': img_idx,
                    'filename': filename,
                    'description': img_description,
                    'prompts': prompts,
                    'probabilities': prob_list
                })
                
                total_processed += 1
                print(f"    [SUCCESS] Processed and saved to CSV")
                
            except Exception as e:
                print(f"    [ERROR] Processing failed: {e}")
                total_errors += 1
    
    # Print summary
    print_section("CLASSIFICATION COMPLETE")
    print(f"  Total images processed: {total_processed}")
    print(f"  Total errors: {total_errors}")
    print(f"  Results saved to: {RESULTS_CSV}")
    
    return all_results


def print_final_summary(all_results):
    """Print a final summary of the classification results."""
    print_section("FINAL SUMMARY")
    
    if not all_results:
        print("  No results to summarize.")
        return
    
    print(f"  Total images classified: {len(all_results)}")
    print()
    
    # Calculate average probability for each prompt position
    print("  Average probability by prompt position:")
    print("  (Position 1 = Most accurate, Position 6 = Least accurate)")
    print()
    
    avg_probs = [0.0] * 6
    for result in all_results:
        for i, prob in enumerate(result['probabilities']):
            avg_probs[i] += prob
    
    for i in range(6):
        avg_probs[i] /= len(all_results)
        print(f"    Prompt {i+1}: {100*avg_probs[i]:.2f}%")
    
    # Find best and worst classifications
    print()
    print("  Top 5 highest confidence classifications:")
    
    best_probs = []
    for result in all_results:
        max_prob = max(result['probabilities'])
        max_idx = result['probabilities'].index(max_prob)
        best_probs.append((max_prob, result['filename'], result['prompts'][max_idx]))
    
    best_probs.sort(reverse=True)
    for prob, filename, prompt in best_probs[:5]:
        print(f"    {100*prob:.1f}%: {filename}")
        print(f"           Prompt: {prompt[:50]}...")
    
    print()
    print_separator('=')
    print("  EXPERIMENT COMPLETE!")
    print_separator('=')


def generate_markdown_printout(all_results):
    """Generate a markdown document with embedded images and results."""
    print_section("GENERATING MARKDOWN PRINTOUT WITH IMAGES")
    
    md_content = []
    
    # Header
    md_content.append("# CLIP Zero-Shot Image Classification - Visual Printout\n")
    md_content.append("```")
    md_content.append("======================================================================")
    md_content.append("Author: Ryan Kamp")
    md_content.append("Affiliation: Department of Computer Science, University of Cincinnati")
    md_content.append("Location: Cincinnati, OH, USA")
    md_content.append("GitHub: https://github.com/ryanjosephkamp")
    md_content.append("Course: CS6078 Generative AI")
    md_content.append("Assignment: Assignment 6 – CLIP (Chapter 3 of Hands-on GenAI)")
    md_content.append("Date: February 04, 2026")
    md_content.append("kamp_hw6.py Visual Printout")
    md_content.append("======================================================================")
    md_content.append("```\n")
    
    md_content.append(f"**Experiment Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    md_content.append(f"**Total Images Classified:** {len(all_results)}\n")
    md_content.append("---\n")
    
    # Group results by category
    results_by_category = {}
    for result in all_results:
        cat = result['category']
        if cat not in results_by_category:
            results_by_category[cat] = []
        results_by_category[cat].append(result)
    
    # Process each category
    for cat_idx, category in enumerate(CATEGORIES):
        if category not in results_by_category:
            continue
            
        md_content.append(f"\n## Category {cat_idx + 1}/10: {category.upper()}\n")
        md_content.append("---\n")
        
        for result in results_by_category[category]:
            filename = result['filename']
            img_idx = result['idx']
            description = result.get('description', 'No description available')
            prompts = result['prompts']
            probs = result['probabilities']
            
            # Image section
            md_content.append(f"### Image [{img_idx + 1}/10]: `{filename}`\n")
            
            # Embed image using relative path
            img_path = f"HW6_images/{category}_images/{filename}"
            md_content.append(f"![{filename}]({img_path})\n")
            
            # Description
            md_content.append(f"**Description:** {description}\n")
            
            # Prompts and Probabilities table
            md_content.append("\n**Prompts and Probabilities:**\n")
            md_content.append("| Rank | Probability | Prompt |")
            md_content.append("|------|-------------|--------|")
            
            # Sort by probability
            sorted_results = sorted(zip(probs, prompts), reverse=True)
            for rank, (prob, prompt) in enumerate(sorted_results, 1):
                md_content.append(f"| {rank} | {100*prob:5.1f}% | {prompt} |")
            
            md_content.append("\n---\n")
    
    # Final Summary
    md_content.append("\n## Final Summary\n")
    md_content.append(f"**Total images classified:** {len(all_results)}\n")
    
    # Calculate averages
    avg_probs = [0.0] * 6
    for result in all_results:
        for i, prob in enumerate(result['probabilities']):
            avg_probs[i] += prob
    for i in range(6):
        avg_probs[i] /= len(all_results)
    
    md_content.append("\n**Average probability by prompt position:**\n")
    md_content.append("| Position | Description | Average Probability |")
    md_content.append("|----------|-------------|---------------------|")
    positions = ["Most Accurate", "Moderately Accurate", "Somewhat Accurate", 
                 "Somewhat Inaccurate", "Moderately Inaccurate", "Least Accurate"]
    for i in range(6):
        md_content.append(f"| Prompt {i+1} | {positions[i]} | {100*avg_probs[i]:.2f}% |")
    
    # Top 5 classifications
    md_content.append("\n**Top 5 highest confidence classifications:**\n")
    best_probs = []
    for result in all_results:
        max_prob = max(result['probabilities'])
        max_idx = result['probabilities'].index(max_prob)
        best_probs.append((max_prob, result['filename'], result['prompts'][max_idx], 
                          result.get('description', '')))
    
    best_probs.sort(reverse=True)
    md_content.append("| Rank | Confidence | Image | Winning Prompt |")
    md_content.append("|------|------------|-------|----------------|")
    for rank, (prob, filename, prompt, desc) in enumerate(best_probs[:5], 1):
        md_content.append(f"| {rank} | {100*prob:.1f}% | {filename} | {prompt[:40]}... |")
    
    md_content.append("\n---\n")
    md_content.append("*Generated by kamp_hw6.py*\n")
    
    # Write to file
    with open(PRINTOUT_IMAGES_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_content))
    
    print(f"  Generated: {PRINTOUT_IMAGES_FILE}")
    print(f"  This markdown file includes embedded images for visual review.")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to run the complete experiment."""
    
    # Set up dual output (console + file)
    dual_output = DualOutput(PRINTOUT_FILE)
    sys.stdout = dual_output
    
    try:
        # Print header
        print(HEADER)
        print(f"  Experiment Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        # Step 1: Download all images
        successful, failed = download_all_images()
        check_photo_checksums()
        
        if failed > 0:
            print(f"\n  WARNING: {failed} images failed to download.")
            print("  Some classifications may be skipped.")
        
        # Step 2: Save prompts to JSON
        save_prompts_to_json()
        
        # Step 3: Run CLIP classification
        all_results = run_clip_classification()
        
        # Step 4: Print final summary
        print_final_summary(all_results)
        
        # Step 5: Generate markdown printout with images
        generate_markdown_printout(all_results)
        
        print(f"\n  Experiment End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n  Full printout saved to: {PRINTOUT_FILE}")
        print(f"  Visual printout saved to: {PRINTOUT_IMAGES_FILE}")
        
    finally:
        # Restore stdout and close log file
        sys.stdout = dual_output.terminal
        dual_output.close()
        
        print(f"\nExperiment complete! Check {PRINTOUT_FILE} for full log.")
        print(f"Visual printout with images: {PRINTOUT_IMAGES_FILE}")


if __name__ == "__main__":
    main()
