# City Generator

Generates a whole planet with terrain, seas, cities, villages and one connected road network,
with cars driving on it. You choose the diameter, up to the size of Earth. Scenery is made as
you fly towards it, so a planet of any size is ready in a second or two.

## Run it

```powershell
cargo run --release
```

Needs [Rust](https://rustup.rs) and nothing else. On Windows the GNU toolchain works without
Visual Studio.

| Planet | Diameter | Roughly |
|---|---|---|
| Tiny | 10 km | A city or three, some villages, and a very close horizon |
| Small (default) | 100 km | 100 cities, 700 villages |
| Medium | 1,000 km | 22,000 cities |
| Moon | 3,474 km | 90,000 cities |
| Earth | 12,742 km | 1.5 to 1.7 million cities |

Cities and buildings are always life-size; a bigger planet has more of them.

| Option | Meaning |
|---|---|
| `--diameter 250` | Kilometres, 8 to 14000, or `tiny`, `small`, `medium`, `moon`, `earth` |
| `--seed 7` | The same seed and settings always give the same planet |
| `--hills 0.6` | 0 is flat, 1 is mountainous |
| `--water 0.7` | Share of the surface under the sea, 0 to 0.9 |
| `--traffic 1.5` | Amount of traffic, 0 to 2 |
| `--export area.json` | Write the capital's area as JSON: roads, lanes, signals, buildings |
| `--headless` | Print statistics without opening a window |
| `--shots folder` | Save a set of screenshots, then exit |
| `--bench` | Fly around several planets and report frame times (keep the window visible) |

**Controls:** drag to look, `WASD` to fly over the surface, `Q`/`E` down and up, `Shift`
faster, mouse wheel changes speed, `L` shows lanes, `Tab` hides the panel. Speed grows with
height, so you can go from a street to orbit by holding `E`.

## How a planet is made

The globe is a cube blown up onto a sphere. Each face is divided into tiles of about 4 km.

1. **Survey** (`Planet::new`): decides for every tile border on the planet whether a road
   crosses it, so that all settlements are linked. Landmasses are joined by causeways.
2. **Tiles** (`World::generate`): each tile is generated on its own, in any order. Terrain,
   forests and climate are functions of the position on the globe, so they continue across
   borders. Roads cross a border only at a *gate*, whose place, height and width both tiles
   work out identically.

Within a tile:

1. **Settlements**: a random number around an average that depends on how pleasant the
   region is. Gentle, dry sites are preferred.
2. **Streets**: warped grids, rings and spokes, or irregular village lanes.
3. **Roads between settlements and gates**: a spanning tree plus some shortcuts, avoiding
   steep ground and water.
4. **Junctions**: roundabouts, traffic lights, all-way stops or priority junctions.
5. **Heights**: roads keep to a maximum gradient; the ground is cut and filled to meet them.
6. **Lots**: buildings, car parks, parks, footpaths and farms along the roads.

## How it stays fast

- Tiles and globe patches are generated on background threads, and copied to the graphics
  card a little at a time.
- Distant ground is drawn as ever larger patches; detail is loaded within about 9 km.
- Trees and cars are drawn in batches, with fewer, simpler trees in the distance.
- Positions on the globe are 64-bit and everything is drawn relative to the camera, so
  nothing shakes or flickers on an Earth-sized planet.

## Cars

`Traffic` (`src/traffic.rs`) drives the cars and does no drawing, so other engines can use
it. Cars follow lanes, keep their distance, slow for bends, obey signs and signals, give way,
merge, and carry on into the next tile. They are simulated within about 2.5 km of the camera.

They use the road data in `world.roads` (`RoadNetwork`), which is also in the JSON export:
- **`lanes`**: one per driving lane, with a 3D path (`points`), speed limit, length, stop
  line position (`stop_at`) and neighbouring lanes for lane changes.
- **`connectors`**: every legal movement through a junction, joining one lane to another with
  its own 3D path. `right_of_way` is the sign or signal, `conflicts` lists movements that
  cross it, and `yields_to` lists those that go first.
- **`nodes`**: junctions with their control type and signal timing.

Traffic drives on the right. Units are metres; x is east, y is up, z is south.

```rust
let route = world.roads.route(from_lane, to_lane);             // lanes and connectors to follow
let (lane, distance) = world.roads.nearest_lane(position)?;
let (position, heading) = RoadNetwork::pose(&lane.points, distance);
let light = world.roads.light(connector, time_seconds);        // green, yellow or red
```

`examples/drive_route.rs` drives a single car along a planned route:

```powershell
cargo run --release --example drive_route
```

Coordinates are flat within a tile. `world.frame.to_planet(position)` gives the position on
the globe, in metres from its centre.
Car parks (`world.parking`) list every stall with its position and heading, the drivable
aisles, and the lane that gives access.

## Limits

- Traffic drives on the right, and cars do not change lanes or overtake.
- Roads cross water on causeways; there are no bridges or tunnels.
- Small islands stay uninhabited.
- Cars exist only near the camera: ones you leave behind are forgotten.

## Code map

| File | Contents |
|---|---|
| `src/planet.rs` | The globe, its climate, and which tiles are joined by road |
| `src/world.rs` | Generating one tile, trails, trees and JSON export |
| `src/terrain.rs` | Heightfield and earthworks |
| `src/settlement.rs` | How many settlements, and where |
| `src/streets.rs`, `src/highways.rs` | Road layouts in and between settlements |
| `src/plan.rs` | The road graph while it is being edited |
| `src/network.rs` | Final roads, junction types, signals, heights |
| `src/lanes.rs` | Lanes, connectors, right of way, routing |
| `src/lots.rs` | Buildings, car parks, parks |
| `src/traffic.rs` | Moving cars |
| `src/mesh.rs` | Triangles for everything |
| `src/main.rs`, `src/viewer/` | The app: window, camera, panel, streaming, renderer |

## Tests

```powershell
cargo test --release
```

These take about a minute. They check that every road on planets up to Earth size is
connected, that roads, lanes and ground line up across tile borders, that roads never cross
without a junction, gradients stay within limits, no building stands on a road, and that
traffic keeps flowing with cars practically never overlapping.