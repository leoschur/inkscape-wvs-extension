#!/usr/bin/env python
# coding=utf-8
#
# Copyright (C) 2024 Leo Schurrer, [YOUR EMAIL]
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
#
"""
Description of this extension
"""

# import image_embed, image_extract, image_attributes
import os
from typing import Iterable, List
import urllib.request as urllib
import urllib.parse as urlparse
import inkex
import numpy as np
from rasterisation import raster_polygon
from foronoi.graph import Vertex, HalfEdge
from inkex.localization import inkex_gettext as _
from inkex.elements import Group, PathElement, Polygon as SVGPolygon
from foronoi import Voronoi, Polygon, Point
# from inkex.colors import rgb_to_hsl
from argparse import ArgumentParser
from PIL import Image, PyAccess
from base64 import decodebytes
from io import BytesIO


class WeightedStippling(inkex.EffectExtension):
    """Please rename this class, don't keep it unnamed"""
    # self.options."option_name"

    def __init__(self):
        super().__init__()

    def add_arguments(self, pars: ArgumentParser):
        # alpha, lightness
        default_threshold = inkex.Color("#cccccc")
        default_threshold.alpha = 0.1
        pars.add_argument("--tab")
        pars.add_argument(
            "--selected_only",
            type=inkex.Boolean,
            help="Extract only selected images",
            default=True,
        )
        pars.add_argument("--use_color", type=inkex.Boolean, default=False)
        pars.add_argument("--size_option", type=str, default="fix")
        pars.add_argument("--r", type=float, default=1.0)
        pars.add_argument("--num_points", type=int, default=100)
        pars.add_argument("--iterations", type=int, default=10)
        pars.add_argument("--threshold", type=inkex.Color,
                          default=default_threshold)

    def effect(self):
        elems: Iterable[inkex.BaseElement] = self.svg.selection.filter(
            inkex.Image)
        # if self.options.selected_only
        # else self.svg.xpath("//svg:image")
        c: inkex.Color = self.options.threshold
        min_alpha = c.alpha
        c = c.to_rgb()  # drop the alpha channel
        max_lightness = c.lightness

        if len(elems) == 0:
            return

        for _, elem in enumerate(elems):
            id = elem.get("id")
            x_pos_svg, y_pos_svg = float(elem.get("x")), float(elem.get("y"))
            width_svg, height_svg = float(
                elem.get("width")), float(elem.get("height"))
            img, data_format = self.prepare(elem)
            if data_format == None:
                continue
            height_img, width_img = img.shape[0], img.shape[1]

            def cvt_svgpos_to_imgpos(pos):
                ''' shape of input must be [[x0..xn],[y0..yn]] '''
                return np.rint(np.vstack((
                    pos[0] / width_svg * (width_img - .5),
                    pos[1] / height_svg * (height_img - .5)))).astype(int)

            def cvt_imgpos_to_svgpos(pos):
                ''' shape of input must be [[y0,x0],..,[yn,xn]] '''
                return np.vstack((
                    pos[:, 1] / width_img * width_svg,
                    pos[:, 0] / height_img * height_svg,
                )).T

            # TODO option to select shape to use instead of only circle
            # TODO create stippling
            g = Group.new(
                f"Stippling {id}",
                id=f"{id}-stippling",
                transform=f"translate({x_pos_svg},{y_pos_svg})")

            # generate initial points
            rng = np.random.default_rng()  # TODO allow seed as option
            valid_pixels = np.argwhere((min_alpha * 255) < img[:, :, 3])
            if len(valid_pixels) == 0:
                self.msg(
                    f"NO valid pixels in \"{id}\" to place points.\
                    Try lowering alpha threshold")
                continue
            samples_indices = rng.choice(
                len(valid_pixels),
                self.options.num_points,
                replace=True)
            points = cvt_imgpos_to_svgpos(valid_pixels[samples_indices])
            points += rng.random(points.shape, dtype=float)
            # px_points = cvt_svgpos_to_imgpos(points.T)

            # Voronoi
            bb = Polygon(
                [(0., 0.), (width_svg, 0.), (width_svg, height_svg), (0., height_svg)])

            vor = Voronoi(bb)
            vor.create_diagram(points)
            edges: List[HalfEdge] = vor.edges
            vertices = vor.vertices
            # order from points is maintained
            sites: List[Point] = vor.sites

            # sites to dot of size area * 0.01
            p = g.add(PathElement(
                id="voronoi-site-points",
                d=self.sites_to_path(sites, self.options.r)))

            # for site in sites:
            #     p = g.add(PathElement(
            #         d=self.site_to_path(site, self.options.r)))
            #     p.style = {
            #         "stroke": "#505050",
            #         "stroke-width": str(self.svg.to_dimensionless("0.5px")),
            #         "fill": "#606060",
            #         "stroke-linecap": "round",
            #         "stroke-linejoin": "round",
            #     }

            # polies = [self.site_to_polygon(s) for s in sites]

            # test = [self.polygon_to_pathelement(
            #     * self.site_to_polygon(s)) for s in sites]
            # test_group = Group.new("testgroup")
            # for t in test:
            #     test_group.add(t)
            # g.add(test_group)

            # voronoi edges (not doubled)
            # p = g.add(PathElement(
            #     id="voronoi-edges",
            #     style="stroke:#000000;stroke-opacity:1;stroke-width:0.3;",
            #     d=self.edges_to_path(edges)))

            # p = g.add(PathElement(
            #     d=self.vertices_to_path(vertices, self.options.r)))
            # p.style = {
            #     "stroke": "#505050",
            #     "stroke-width": str(self.svg.to_dimensionless("0.005px")),
            #     "fill": "#606060",
            #     "stroke-linecap": "round",
            #     "stroke-linejoin": "round",
            # }

            elem.addnext(g)

    @staticmethod
    def mime_to_format(mime):
        """Return a file extension (incl. leading dot) based on the mime type"""
        # Most extensions are automatic (i.e. extension is same as minor part of mime type)
        part = mime.split("/", 1)[1].split("+")[0]
        return {
            # These are the non-matching ones.
            "svg+xml": "svg",
            "jpeg": "jpg",
            "icon": "ico",
        }.get(part, part)

    def prepare(self, node: inkex.BaseElement):
        """Check if we can process the data attribute"""
        img: Image.Image
        px: PyAccess.PyAccess
        xlink = node.get("xlink:href")
        if xlink is None:
            inkex.errormsg(
                _(f"Unable to open image: SVG xlink:href not found on node '{node.get_id()}'"))
            return None, None

        if xlink.startswith("data:"):
            # data embedded
            try:
                data = xlink[5:]
                (mimetype, data) = data.split(";", 1)
                (base, data) = data.split(",", 1)
                data = data.replace("&#10;", "\n")
                data_format = self.mime_to_format(mimetype)
            except (ValueError, IndexError):
                inkex.errormsg(_("Invalid image format found."))
                return None, None
            if base != "base64":
                inkex.errormsg(_("Unable to decode encoding {}.").format(base))
                return None, None
            try:
                img = Image.open(BytesIO(decodebytes(bytes(data, "ascii"))))
            except:
                inkex.errormsg(
                    _(f"Unlable to read image bytes {node.get_id()}."))
                return None, None

        else:
            # file linked
            # FIXME figure out what breaks xlink:href by removing `../../` looks like absolute path to ~\
            url = urlparse.urlparse(f"{xlink}")
            href = urllib.url2pathname(url.path)
            # Look relative to the *temporary* filename instead of the original filename.
            try:
                # FIXME this will allways return %appdata%\Local\Temp director ?
                cwd = os.path.dirname(self.options.input_file)
            except TypeError:
                cwd = None
            # path = self.absolute_href(href or "", cwd=cwd)
            path = os.path.join(cwd, href)
            self.msg(f"File {node.get_id()},\n Path {path}\n")
            # Backup directory where we can find the image
            if not os.path.isfile(path):
                inkex.errormsg(
                    _(f'File not found "{path}".')
                )
                return None, None
            try:
                img = Image.open(path)
            except:
                inkex.errormsg(
                    _(f"Unlable to open linked image {node.get_id()}."))
                return None, None

        # Convert to HSV but preserve Alpha Channel when available?
        data_format = img.format_description if img.format_description else data_format
        alpha = np.array(img.getchannel('A'))
        img_np = np.dstack((np.array(img.convert("HSV")), alpha))

        self.msg(f"Numpy Image {img_np.shape}")
        return img_np, data_format

    @staticmethod
    def vertices_to_path(vertices: List[Vertex], r: float = 1):
        # draw cirlce (https://stackoverflow.com/a/10477334/13590313)
        # M x,y
        # m -r,0
        # a r,r 0 1 0 (2r),0 r,r 0 1 0 -(2r),0
        return " ".join([f"M {p.x},{p.y}\
                          m -{r},0 a {r},{r} 0,1 0 {2*r},0 {r},{r} 0,1 0 -{2*r},0"
                         for p in vertices])

    @staticmethod
    def site_to_polygon(site: Point):
        vertices = np.array([v.xy for v in site.vertices()])
        # TODO check if order of vertices actually correspondes to edges
        # edges = np.array([[b.origin, b.target] for b in site.borders()])
        i0 = np.arange(vertices.shape[0])
        i1 = np.roll(i0, -1)
        edges = np.vstack((i0, i1)).T
        # calculate center of mass
        size = site.area()
        e = vertices[edges]
        # vertices[edges][:, 0] + vertices[edges][:, 1]
        center = ((e[:, 0] + e[:, 1]) * np.atleast_2d(e[:, 0, 0]
                  * e[:, 1, 1]-e[:, 1, 0]*e[:, 0, 1]).T).sum(axis=0) / (6 * size)
        return (vertices, edges, center, size)

    @staticmethod
    def polygon_to_pathelement(vertices, edges, center, size):
        return SVGPolygon(
            id=str(np.around(center, 2)),
            fill=f"#AA99{hex(255 - int(np.round(255. * 2. * np.arctan(size * 0.25) / np.pi)))[2:]}",
            points=" ".join([f"{v[0]},{v[1]}" for v in vertices]))

    @staticmethod
    def sites_to_path(sites: List[Point], r: float = 1):
        arr = [(s.xy, s.area() * 0.01) for s in sites]
        return " ".join([f"M {a[0][0]},{a[0][1]} m -{a[1]},0 a {a[1]},{a[1]} 0,1 0 {2*a[1]},0 {a[1]},{a[1]} 0,1 0 -{2*a[1]},0"
                         for a in arr])

    @staticmethod
    def site_to_path(site: Point, r: float = 1):
        e: HalfEdge | None = site.first_edge
        if e == None:
            return ""
        p = f"M {e.origin.x},{e.origin.y} "
        while True:
            e = e.next()
            if e == None or e == site.first_edge:
                break
            p += f"L {e.origin.x},{e.origin.y} "
            return ""
        return p

    @staticmethod
    def edges_to_path(edges: List[HalfEdge]):
        return " ".join([f"M {e.origin.x},{e.origin.y} L {e.target.x},{e.target.y}" for e in edges])


if __name__ == '__main__':
    WeightedStippling().run()
