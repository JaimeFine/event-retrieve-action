// Transport and visualization-free harness for the upstream getSafeAction callback.
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <memory>
#include <Eigen/Core>
#include <navigation_runner/solver.h>
#include <onboard_detector/dbscan.h>
namespace navigation_runner {
struct Triple { double x=0,y=0,z=0; };
struct GetSafeAction {
 struct Request {Triple agent_position,agent_velocity,rl_velocity; double agent_size=.3,max_velocity=std::sqrt(3.);
 std::vector<Triple> obs_position,obs_velocity,obs_size; std::vector<double> laser_points;};
 struct Response { Triple safe_action; };
}; }
namespace safeAction {
class Agent { public:
 double timeHorizon_=2.,timeStep_=.05,minHeight_=.7,maxHeight_=1.3,safetyDist_=.3; bool useSafetyInStatic_=true;
 std::vector<Vector3> staticObsPosVec_,dynObsPosVec_; std::vector<double> staticObsSizeVec_,dynObsSizeVec_;
 std::shared_ptr<onboardDetector::DBSCAN> dbCluster_;
 Plane getORCAPlane(const Vector3&,const Vector3&,double,const Vector3&,const Vector3&,double,bool,bool&);
 bool getSafeAction(navigation_runner::GetSafeAction::Request&, navigation_runner::GetSafeAction::Response&);
 void getClusters(const std::vector<Eigen::Vector3d>&, std::vector<std::vector<Eigen::Vector3d>>&);
};
#include "upstream_callbacks.inc"
}
namespace nr=navigation_runner;
bool read3(nr::Triple& v){return bool(std::cin>>v.x>>v.y>>v.z);}
int main(){nr::GetSafeAction::Request req; nr::GetSafeAction::Response res; int count;
 if(!read3(req.agent_position)||!read3(req.agent_velocity)||!read3(req.rl_velocity)||!(std::cin>>count)||count<0||count>5)return 2;
 for(int i=0;i<count;i++){nr::Triple p,v,s;if(!read3(p)||!read3(v)||!read3(s)||std::min({s.x,s.y,s.z})<=0)return 2;req.obs_position.push_back(p);req.obs_velocity.push_back(v);req.obs_size.push_back(s);}
 for(int i=0;i<432;i++){double x;if(!(std::cin>>x))return 2;req.laser_points.push_back(x);}
 safeAction::Agent a; if(!a.getSafeAction(req,res))return 3; auto v=res.safe_action;
 if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z))return 4;
 std::cout<<std::setprecision(17)<<v.x<<' '<<v.y<<' '<<v.z<<'\n';}
