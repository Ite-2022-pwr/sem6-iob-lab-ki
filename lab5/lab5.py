import numpy as np
from matplotlib import pyplot as plt

plt.rcParams['figure.figsize'] = [12, 8]

EPSILON = 0.0001


def reflect(vector, normal_vector):
    """Returns reflected vector."""
    n_dot_l = np.dot(vector, normal_vector)
    return vector - normal_vector * (2 * n_dot_l)


def normalize(vector):
    """Return normalized vector (length 1)."""
    return vector / np.sqrt((vector**2).sum())


class Ray:
    """Ray class."""
    def __init__(self, starting_point, direction):
        """Ray consist of starting point and direction vector."""
        self.starting_point = starting_point
        self.direction = direction


class Light:
    """Light class."""
    def __init__(self, position):
        """The constructor.

        :param np.array position: The position of light
        :param np.array ambient: Ambient light RGB
        :param np.array diffuse: Diffuse light RGB
        :param np.array specular: Specular light RGB
        """
        self.position = position
        self.ambient=np.array([0, 0, 0])
        self.diffuse=np.array([0, 1, 1])
        self.specular=np.array([1, 1, 0])


class SceneObject:
    """The base class for every scene object."""
    def __init__(
        self,
        ambient=np.array([0, 0, 0]),
        diffuse=np.array([0.6, 0.7, 0.8]),
        specular=np.array([0.8, 0.8, 0.8]),
        shining=25
    ):
        """The constructor.

        :param np.array ambient: Ambient color RGB
        :param np.array diffuse: Diffuse color RGB
        :param np.array specular: Specular color RGB
        :param float shining: Shinging parameter (Phong model)
        """
        self.ambient = ambient
        self.diffuse = diffuse
        self.specular = specular
        self.shining = shining

    def get_normal(self, cross_point):
        """Should return a normal vector in a given cross point.

        :param np.array cross_point
        """
        raise NotImplementedError

    def trace(self, ray):
        """Checks whenever ray intersect with an object.

        :param Ray ray: Ray to check intersection with.
        :return: tuple(cross_point, distance)
            cross_point is a point on a surface hit by the ray.
            distance is the distance from the starting point of the ray.
            If there is no intersection return (None, None).
        """
        raise NotImplementedError

    def get_color(self, cross_point, obs_vector, scene):
        """Returns a color of an object in a given point.

        :param np.array cross_point: a point on a surface
        :param np.array obs_vector: observation vector used in Phong model
        :param Scene scene: A scene object (for lights)
        """

        color = self.ambient * scene.ambient
        light = scene.light

        normal = self.get_normal(cross_point)
        light_vector = normalize(light.position - cross_point)
        n_dot_l = np.dot(light_vector, normal)
        reflection_vector = normalize(reflect(-1 * light_vector, normal))

        v_dot_r = np.dot(reflection_vector, -obs_vector)

        if v_dot_r < 0:
            v_dot_r = 0

        if n_dot_l > 0:
            color += (
                (self.diffuse * light.diffuse * n_dot_l) +
                (self.specular * light.specular * v_dot_r**self.shining) +
                (self.ambient * light.ambient)
            )

        return color


class Sphere(SceneObject):
    """An implementation of a sphere object."""
    def __init__(
        self,
        position,
        radius,
        ambient=np.array([0, 0, 0]),
        diffuse=np.array([0.6, 0.7, 0.8]),
        specular=np.array([0.8, 0.8, 0.8]),
        shining=25
    ):
        """The constructor.

        :param np.array position: position of a center of a sphere
        :param float radius: a radius of a sphere
        """
        super(Sphere, self).__init__(
            ambient=ambient,
            diffuse=diffuse,
            specular=specular,
            shining=shining
        )
        self.position = position
        self.radius = radius

    def get_normal(self, cross_point):
        return normalize(cross_point - self.position)

    def trace(self, ray):
        """Returns cross point and distance or None."""
        distance = ray.starting_point - self.position

        a = np.dot(ray.direction, ray.direction)
        b = 2 * np.dot(ray.direction, distance)
        c = np.dot(distance, distance) - self.radius**2
        d = b**2 - 4*a*c

        if d < 0:
            return (None, None)

        sqrt_d = d**(0.5)
        denominator = 1 / (2 * a)

        if d > 0:
            r1 = (-b - sqrt_d) * denominator
            r2 = (-b + sqrt_d) * denominator
            if r1 < EPSILON:
                if r2 < EPSILON:
                    return (None, None)
                r1 = r2
        else:
            r1 = -b * denominator
            if r1 < EPSILON:
                return (None, None)

        cross_point = ray.starting_point + r1 * ray.direction
        return cross_point, r1


class Camera:
    """Implementation of a Camera object."""
    def __init__(
        self,
        position = np.array([0, 0, -3]),
        look_at = np.array([0, 0, 0]),
    ):
        """The constructor.

        :param np.array position: Position of the camera.
        :param np.array look_at: A point that the camera is looking at.
        """
        self.z_near = 1
        self.pixel_height = 500
        self.pixel_width = 700
        self.povy = 45
        look = normalize(look_at - position)
        self.up = normalize(np.cross(np.cross(look, np.array([0, 1, 0])), look))
        self.position = position
        self.look_at = look_at
        self.direction = normalize(look_at - position)
        aspect = self.pixel_width / self.pixel_height
        povy = self.povy * np.pi / 180
        self.world_height = 2 * np.tan(povy/2) * self.z_near
        self.world_width = aspect * self.world_height

        center = self.position + self.direction * self.z_near
        width_vector = normalize(np.cross(self.up, self.direction))
        self.translation_vector_x = width_vector * -(self.world_width / self.pixel_width)
        self.translation_vector_y = self.up * -(self.world_height / self.pixel_height)
        self.starting_point = center + width_vector * (self.world_width / 2) + (self.up * self.world_height / 2)

    def get_world_pixel(self, x, y):
        return self.starting_point + self.translation_vector_x * x + self.translation_vector_y * y


class Scene:
    """Container class for objects, light and camera."""
    def __init__(
        self,
        objects,
        light,
        camera
    ):
        self.objects = objects
        self.light = light
        self.camera = camera
        self.ambient = np.array([0.1, 0.1, 0.1])
        self.background = np.array([0, 0, 0])


class RayTracer:
    """RayTracer class."""
    def __init__(self, scene):
        """The constructor.

        :param Scene scene: scene to render
        """
        self.scene = scene

    def generate_image(self):
        """Generates image.

        :return np.array image: The computed image."
        """
        camera = self.scene.camera
        image = np.zeros((camera.pixel_height, camera.pixel_width, 3))
        for y in range(image.shape[0]):
            for x in range(image.shape[1]):
                world_pixel = camera.get_world_pixel(x, y)
                direction = normalize(world_pixel - camera.position)
                image[y][x] = self._get_pixel_color(Ray(world_pixel, direction))
        return image

    def _get_pixel_color(self, ray):
        """Gets a single color based on a ray.

        :return np.array: A hit object color or a background.
        """

        obj, distance, cross_point = self._get_closest_object(ray)

        if not obj:
            return self.scene.background

        return obj.get_color(cross_point, ray.direction, self.scene)

    def _get_closest_object(self, ray):
        """Finds the closes object to the ray.

        :return tuple(scene_object, distance, cross_point)
            scene_object SceneObject: hit object or None (if no hit)
            distance float: Distance to the the scene_object
            cross_point np.array: the interection point.
        """
        closest = None
        min_distance = np.inf
        min_cross_point = None
        for obj in self.scene.objects:
            cross_point, distance = obj.trace(ray)
            if cross_point is not None and distance < min_distance:
                min_distance = distance
                closest = obj
                min_cross_point = cross_point

        return (closest, min_distance, min_cross_point)


def example():
    scene = Scene(
        objects=[Sphere(position=np.array([0, 0, 0]), radius=1.5)],
        light=Light(position=np.array([3, 2, 5])),
        camera=Camera(position=np.array([0, 0, 5]))
    )

    rt = RayTracer(scene)
    image = np.clip(rt.generate_image(), 0, 1)
    plt.imshow(image)
    plt.show()


def zad1():
    scene = Scene(
        objects=[
            Sphere(position=np.array([-4, -2, 0]), radius=0.5, diffuse=np.array([1.0, 1.0, 0.0])),
            Sphere(position=np.array([-2, 0, -2]), radius=2.5, diffuse=np.array([1.0, 0.0, 1.0]))
        ],
        light=Light(position=np.array([4, 3, 6])),
        camera=Camera(position=np.array([0, 0, 10]))
    )

    rt = RayTracer(scene)
    image = np.clip(rt.generate_image(), 0, 1)
    plt.imshow(image)
    plt.show()


### Zad 2 ###
class MyRayTracer(RayTracer):
    def _get_pixel_color(self, ray, depth=3):
        """Gets a single color based on a ray.

        :return np.array: A hit object color or a background.
        """

        obj, distance, cross_point = self._get_closest_object(ray)

        if not obj:
            return self.scene.background

        # Osiągnięto limit odbić - koniec, zwróć wyłącznie kolor obiektu
        if depth == 0:
            return obj.get_color(cross_point, ray.direction, self.scene)
        # W przeciwnym wypadku zwraca sume koloru obiektu i koloru odbicia
        normal = normalize(obj.get_normal(cross_point))
        reflected_direction = reflect(ray.direction, normal)
        reflected_ray = Ray(cross_point, reflected_direction)

        # Połącz kolor obiektu z odbitym kolorem
        local_color = obj.get_color(cross_point, ray.direction, self.scene)
        reflected_color = self._get_pixel_color(reflected_ray, depth=depth - 1)

        return 0.5 * local_color + 0.5 * reflected_color


def zad2():
    # Te same parametry co w zad 1
    scene = Scene(
        objects=[
            Sphere(position=np.array([-4, -2, 0]), radius=0.5, diffuse=np.array([1.0, 1.0, 0.0])),
            Sphere(position=np.array([-2, 0, -2]), radius=2.5, diffuse=np.array([1.0, 0.0, 1.0]))
        ],
        light=Light(position=np.array([4, 3, 6])),
        camera=Camera(position=np.array([0, 0, 10]))
    )

    rt = MyRayTracer(scene)
    image = np.clip(rt.generate_image(), 0, 1)
    plt.imshow(image)
    plt.show()


### Zad 3 ###
class MySphere(Sphere):
    def get_color(self, cross_point, obs_vector, scene):
        """Returns a color of an object in a given point.

        :param np.array cross_point: a point on a surface
        :param np.array obs_vector: observation vector used in Phong model
        :param Scene scene: A scene object (for lights)
        """
        color = self.ambient * scene.ambient
        light = scene.light

        normal = self.get_normal(cross_point)
        light_vector = normalize(light.position - cross_point)
        n_dot_l = np.dot(light_vector, normal)
        reflection_vector = normalize(reflect(-1 * light_vector, normal))

        interference = None
        for obj in scene.objects:
            first, second = obj.trace(Ray(cross_point, light_vector))
            if first is not None:
                interference = first
                break
        v_dot_r = np.dot(reflection_vector, -obs_vector)

        if v_dot_r < 0:
            v_dot_r = 0

        if n_dot_l > 0 and interference is None:
            color += (
                    (self.diffuse * light.diffuse * n_dot_l) +
                    (self.specular * light.specular * v_dot_r ** self.shining) +
                    (self.ambient * light.ambient)
            )

        return color


def zad3():
    # Inne parametry
    scene = Scene(
        objects=[
            MySphere(position=np.array([0.5, 2, 2]), radius=0.5, diffuse=np.array([1.0, 1.0, 0.0])),
            MySphere(position=np.array([-2, 0, -2]), radius=2.5, diffuse=np.array([1.0, 0.0, 1.0]))
        ],
        light=Light(position=np.array([4, 3, 6])),
        camera=Camera(position=np.array([0, 0, 10]))
    )

    rt = MyRayTracer(scene)
    image = np.clip(rt.generate_image(), 0, 1)
    plt.imshow(image)
    plt.show()


### Zad 4 ###
from numpy import sqrt

class Scene2:
    """Container class for objects, light and camera."""
    def __init__(
        self,
        objects,
        light,
        camera
    ):
        self.objects = objects
        self.light = light
        self.camera = camera
        self.ambient = np.array([0.1, 0.1, 0.1])
        self.background = np.array([1, 1, 1]) # białe tło


class MySphere2(MySphere):
    def __init__(
            self,
            position,
            radius,
            clarity=0.0,
            refraction=0.0,
            ambient=np.array([0, 0, 0]),
            diffuse=np.array([0.6, 0.7, 0.8]),
            specular=np.array([0.8, 0.8, 0.8]),
            shining=25
    ):
        super(MySphere2, self).__init__(
            ambient=ambient,
            diffuse=diffuse,
            specular=specular,
            shining=shining,
            position=position,
            radius=radius
        )
        self.clarity = clarity
        self.refraction = refraction


class MyRayTracer2(RayTracer):

    @staticmethod
    def compute_refracted_vector(incident, normal, eta):
        """Zwraca wektor załamany wg prawa Snelliusa."""
        cos_theta_i = -np.dot(normal, incident)
        sin2_theta_t = eta ** 2 * (1 - cos_theta_i ** 2)
        if sin2_theta_t > 1.0:
            return None  # całkowite wewnętrzne odbicie
        cos_theta_t = np.sqrt(1.0 - sin2_theta_t)
        return normalize(eta * incident + (eta * cos_theta_i - cos_theta_t) * normal)

    def _get_pixel_color(self, ray, depth=5):
        if depth <= 0:
            return self.scene.background

        hit_obj, _, hit_point = self._get_closest_object(ray)

        if not hit_obj:
            return self.scene.background

        normal = normalize(hit_obj.get_normal(hit_point))
        base_color = hit_obj.get_color(hit_point, ray.direction, self.scene)

        # Odbicie
        reflected = reflect(ray.direction, normal)
        reflected_ray = Ray(hit_point + EPSILON * normal, reflected)
        reflected_color = self._get_pixel_color(reflected_ray, depth - 1)

        # Obsługa przezroczystości
        if isinstance(hit_obj, MySphere2) and hit_obj.clarity > 0:
            refracted = MyRayTracer2.compute_refracted_vector(ray.direction, normal, hit_obj.refraction)
            if refracted is not None:
                refracted_ray = Ray(hit_point - EPSILON * normal, refracted)
                refracted_color = self._get_pixel_color(refracted_ray, depth - 1)

                return (
                        (1 - hit_obj.clarity) * base_color +
                        0.2 * reflected_color +
                        hit_obj.clarity * 0.8 * refracted_color
                )

        # Dla obiektów nieprzezroczystych
        return 0.85 * base_color + 0.15 * reflected_color


def zad4():
    # Inne parametry
    scene = Scene2(
        objects=[
            MySphere2(
                position=np.array([0.2, -0.1, 0]),
                radius=1.60,
                clarity=0.9,
                refraction=0.1
            ),
            MySphere2(
                position=np.array([-0.2, 0.1, -5.3]),
                radius=0.9,
                diffuse=np.array([0.5, 0.7, 0.3])
            )
        ],
        light=Light(position=np.array([3, 2, 5])),
        camera=Camera(position=np.array([0, 0, 8]))
    )

    rt = MyRayTracer2(scene)
    image = np.clip(rt.generate_image(), 0, 1)
    plt.imshow(image)
    plt.show()


def main():
    print("Wybierz zadanie:")
    print("1. Dodatkowa kula")
    print("2. Promienie wtórne")
    print("3. Obsługa cieni")
    print("4. Obsługa obiektów (pół)przezroczystych")
    print("Q. Wyjście")
    print("")

    while True:
        choice = input('Podaj polecenie: ')
        match choice:
            case "1":
                print("Proszę czekać...")
                zad1()
            case "2":
                print("Proszę czekać...")
                zad2()
            case "3":
                print("Proszę czekać...")
                zad3()
            case "4":
                print("Proszę czekać...")
                zad4()
            case "Q" | "q":
                break
            case _:
                print("Niepoprawny wybór!")


if __name__ == '__main__':
    main()