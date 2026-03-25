from PIL import Image

def load_test_data():
    data = [
        {"image": Image.open("data/test_images/dog1.jpg"), "caption": "a dog"},
        {"image": Image.open("data/test_images/cat.jpg"), "caption": "a cat"},
        {"image": Image.open("data/test_images/bird.jpg"), "caption": "a bird"},
        {"image": Image.open("data/test_images/horse.jpg"), "caption": "a horse"},
        {"image": Image.open("data/test_images/car.jpg"), "caption": "a car"},
        {"image": Image.open("data/test_images/bicycle.jpg"), "caption": "a bicycle"},
        {"image": Image.open("data/test_images/plane.jpeg"), "caption": "an airplane"},
        {"image": Image.open("data/test_images/bus.jpg"), "caption": "a bus"},
        {"image": Image.open("data/test_images/person.jpg"), "caption": "a person"},
        {"image": Image.open("data/test_images/running.jpg"), "caption": "a person running"},
        {"image": Image.open("data/test_images/tree.jpg"), "caption": "a tree"},
        {"image": Image.open("data/test_images/house.jpg"), "caption": "a house"},
    ]
    return data