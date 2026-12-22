#include "PairMatch.h"
#include "BasicMath.h"
#ifdef _WIN32
#include "IO.h"
#endif
#include "Parameters.h"
#include "BoundedRaster.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

void skwe_mat3(cv::Mat M1f, cv::Mat &skew_Mf)
{
    cv::Mat skew_Mf_ = cv::Mat(3, 3, CV_32FC1);

    skew_Mf_.at<float>(0, 0) = 0;
    skew_Mf_.at<float>(0, 1) = -M1f.at<float>(2, 0);
    skew_Mf_.at<float>(0, 2) = M1f.at<float>(1, 0);

    skew_Mf_.at<float>(1, 0) = M1f.at<float>(2, 0);
    skew_Mf_.at<float>(1, 1) = 0;
    skew_Mf_.at<float>(1, 2) = -M1f.at<float>(0, 0);

    skew_Mf_.at<float>(2, 0) = -M1f.at<float>(1, 0);
    skew_Mf_.at<float>(2, 1) = M1f.at<float>(0, 0);
    skew_Mf_.at<float>(2, 2) = 0;

    skew_Mf_.copyTo(skew_Mf);
}

void computeFAE(cv::Mat P1, cv::Mat P2, cv::Mat &F_Mf, cv::Mat &AE_Mf)
{

    cv::Mat P1_inv;
    cv::invert(P1, P1_inv, cv::DECOMP_SVD);

    cv::Mat w, u, vt, e;
    // svd  Decomp for null space
    cv::SVD::compute(P1, w, u, vt, cv::SVD::FULL_UV);
    // cv::SVDecomp(P1, w, u, vt);

    cv::Mat C1 = vt.rowRange(3, 4).clone().t();

    cv::Mat x = P2 * C1;

    skwe_mat3(x, e);

    cv::Mat F = e * (P2 * P1_inv);
    F.copyTo(F_Mf);

    // AE
    cv::SVD::compute(F, w, u, vt, cv::SVD::FULL_UV);
    cv::Mat eprime = u.colRange(2, 3).clone();
    cv::Mat e_prime_cross;
    skwe_mat3(eprime, e_prime_cross);

    cv::Mat A = e_prime_cross * F;
    cv::Mat AE = cv::Mat::zeros(1, 12, CV_32FC1);

    float *a = (float *)A.data;
    float *eprime_ = (float *)eprime.data;

    for (int mm = 0; mm < 9; mm++)
        AE.at<float>(0, mm) = a[mm];
    for (int mm = 0; mm < 3; mm++)
        AE.at<float>(0, mm + 9) = eprime_[mm];

    AE.copyTo(AE_Mf);
}

namespace {
struct LineVote
{
    int target;
    float score;
    int homography;
    float bestVoteScore;
};
} // namespace
void guidedMatching(MatchManager *match, int mid1, int mid2, int task_id, float *lines1, float *lines_range,
                    int *lines1_knn, float *lines2, cv::Mat line2_map, int lsize1, int lsize2, float *homos,
                    float *planes, int *planes_line_id, int hom_size, cv::Mat CM, cv::Mat CN, cv::Mat F, float *M1,
                    float *C1, float *M2, float *C2, int knn_num, float dist, int imr, int imc, int topK,
                    const float *lines_range2)
{
    if (topK <= 0) throw std::invalid_argument("top-k must be a positive integer");
    if (lsize1 <= 0 || lsize2 <= 0 || knn_num <= 0) return;

    const bool singleMatch = topK == 1;
    const std::size_t limit = std::min(topK, lsize2);
    float *l1, *l2, *H, *F_ptr, *CM_ptr, *CN_ptr;
    float p1[3], p2[3], p1_[3], p2_[3], vec1[2], vec2[2], p3[3], p4[3];
    float epl1[3], epl2[3], l_f1[3], l_f2[3];
    float epp1[3], epp2[3];
    int addvec[2];
    float p_3d_1[4], p_3d_2[4];

    cv::Vec4i match_cell;
    cv::Vec6f pt3Ds;
    std::vector<cv::Vec6f> pt3Ds_tempall;
    std::vector<cv::Vec4i> matchs_tempall;
    std::vector<int> xx, yy;

    F_ptr = (float *)F.data;
    CM_ptr = (float *)CM.data;
    CN_ptr = (float *)CN.data;

    std::vector<LineVote> homographyVotes;
    homographyVotes.reserve(limit);
    std::vector<LineVote> sourceVotes;
    std::vector<int> targetSlots(lsize2, -1);
    std::vector<std::size_t> seenInSearch(lsize2);
    std::size_t searchId = 0;

    std::vector<int> score_plane(hom_size);
    std::vector<int> lastPlaneVoter(hom_size, -1);
    std::vector<int> match_plane_id;
    std::vector<float> score_match;

    bool buffer_control = false;
    const int buffer = round(dist + 0.5);
    float dis1, dis2, max_depth1, min_depth1, max_depth2, min_depth2, pjl_length;

    for (int i = 0; i < lsize1; i++)
    {
        l1 = lines1 + i * 7;
        sourceVotes.clear();

        min_depth1 = lines_range[i * 4];
        max_depth1 = lines_range[i * 4 + 1];

        min_depth2 = lines_range[i * 4 + 2];
        max_depth2 = lines_range[i * 4 + 3];

        p1[0] = l1[0];
        p1[1] = l1[1];
        p1[2] = 1;

        p2[0] = l1[2];
        p2[1] = l1[3];
        p2[2] = 1;

        mult_3_3_3(F_ptr, p1, epl1);
        mult_3_3_3(F_ptr, p2, epl2);

        for (int j = 0; j < knn_num; j++)
        {
            homographyVotes.clear();
            int lastID = singleMatch ? 0 : -1;
            const int homos_id = lines1_knn[i * knn_num + j];
            H = homos + homos_id * 11 + 2;

            // mapping with homography
            mult_3_3_3(H, p1, p1_);
            mult_3_3_3(H, p2, p2_);
            norm_by_v3(p1_);
            norm_by_v3(p2_);

            cross_v3(p1_, p2_, l_f1);
            const float lf1_norm = std::sqrt(l_f1[0] * l_f1[0] + l_f1[1] * l_f1[1]);
            if (!(lf1_norm > 0.0f) || !std::isfinite(lf1_norm))
                continue;
            const float inv_lf1_norm = 1.0f / lf1_norm;

            //
            vec1[0] = p2_[0] - p1_[0];
            vec1[1] = p2_[1] - p1_[1];
            pjl_length = norm_v2(vec1);

            if (!std::isfinite(pjl_length) || pjl_length > 3 * l1[6] || pjl_length < l1[6] / 3)
                continue;

            if (std::abs(vec1[0]) > std::abs(vec1[1]))
            {
                addvec[0] = 0;
                addvec[1] = 1;
            }
            else
            {
                addvec[0] = 1;
                addvec[1] = 0;
            }

            boundedSearchPixels(p1_[0], p1_[1], p2_[0], p2_[1], imc, imr, buffer + 1, xx, yy);

            ++searchId;
            for (int mm = 0; mm < xx.size(); mm += 6)
                for (int k = -buffer; k <= buffer; k++)
                {
                    buffer_control = !buffer_control;
                    if (buffer_control)
                        continue;

                    const int sx = xx[mm] + k * addvec[0];
                    const int sy = yy[mm] + k * addvec[1];

                    if (sx <= 0 || sx >= imc || sy <= 0 || sy >= imr)
                        continue;

                    const int lid = line2_map.at<int>(sy, sx) - 1;
                    const int previousBest = homographyVotes.empty() ? 0 : homographyVotes.front().target;
                    if (lid < 0 || lid >= lsize2 || lid == lastID || (singleMatch && lid == previousBest))
                        continue;
                    lastID = lid;
                    if (seenInSearch[lid] == searchId)
                        continue;
                    seenInSearch[lid] = searchId;

                    l2 = lines2 + lid * 7;

                    p3[0] = l2[0];
                    p3[1] = l2[1];
                    p3[2] = 1;

                    p4[0] = l2[2];
                    p4[1] = l2[3];
                    p4[2] = 1;

                    vec2[0] = p4[0] - p3[0];
                    vec2[1] = p4[1] - p3[1];

                    cross_v3(p3, p4, l_f2);
                    // check direction
                    // make sure they are in the same directiom
                    if (vec1[0] * vec2[0] + vec1[1] * vec2[1] < 0)
                        continue;

                    // check epipolar line
                    cross_v3(l_f2, epl1, epp1);
                    cross_v3(l_f2, epl2, epp2);
                    norm_by_v3(epp1);
                    norm_by_v3(epp2);

                    // two lines intersection;
                    if (!twoLines_intersec(epp1, epp2, p3, p4, LINE_OVERLAP))
                        continue;

                    // distance check
                    dis1 = std::abs(p3[0] * l_f1[0] + p3[1] * l_f1[1] + l_f1[2]) * inv_lf1_norm;
                    if (dis1 > dist)
                        continue;

                    dis2 = std::abs(p4[0] * l_f1[0] + p4[1] * l_f1[1] + l_f1[2]) * inv_lf1_norm;
                    if (dis2 > dist)
                        continue;

                    // intersection check
                    if (!twoLines_intersec(p3, p4, p1_, p2_, LINE_OVERLAP))
                        continue;

                    if (!tringulate3Dline(CN_ptr, l2, M1, C1, l1, p_3d_1, p_3d_2))
                        continue;

                    const float w1 = CM_ptr[11] + CM_ptr[8] * p_3d_1[0] + CM_ptr[9] * p_3d_1[1] + CM_ptr[10] * p_3d_1[2];
                    const float w2 = CM_ptr[11] + CM_ptr[8] * p_3d_2[0] + CM_ptr[9] * p_3d_2[1] + CM_ptr[10] * p_3d_2[2];
                    if (w1 < min_depth1 || w1 > max_depth1 || w2 < min_depth2 || w2 > max_depth2)
                        continue;

                    if (lines_range2 != nullptr)
                    {
                        const float w1_c2 = CN_ptr[11] + CN_ptr[8] * p_3d_1[0] + CN_ptr[9] * p_3d_1[1] + CN_ptr[10] * p_3d_1[2];
                        const float w2_c2 = CN_ptr[11] + CN_ptr[8] * p_3d_2[0] + CN_ptr[9] * p_3d_2[1] + CN_ptr[10] * p_3d_2[2];
                        if (!std::isfinite(w1_c2) || !std::isfinite(w2_c2) || w1_c2 <= 1e-3f || w2_c2 <= 1e-3f)
                            continue;
                        const float *r2 = lines_range2 + lid * 4;
                        const float min_d2 = std::min(r2[0], r2[2]);
                        const float max_d2 = std::max(r2[1], r2[3]);
                        const float w_mid_c2 = 0.5f * (w1_c2 + w2_c2);
                        if (std::isfinite(min_d2) && std::isfinite(max_d2) && min_d2 <= max_d2 &&
                            (w_mid_c2 < min_d2 || w_mid_c2 > max_d2))
                            continue;
                    }

                    const float score = exp(-max_2(dis2, dis1) / (2 * dist));
                    if (!(score > 0) || (homographyVotes.size() == limit && score <= homographyVotes.back().score))
                        continue;

                    // Stable ties keep the original raster search order.
                    const auto position = std::find_if(homographyVotes.begin(), homographyVotes.end(),
                        [score](const LineVote& vote) { return score > vote.score; });
                    homographyVotes.insert(position, {lid, score, homos_id, score});
                    if (homographyVotes.size() > limit)
                        homographyVotes.pop_back();
                }

            for (const LineVote& vote : homographyVotes)
            {
                // K=1 retains the original matcher's zero sentinel.
                if (singleMatch && vote.target == 0)
                    continue;
                int& slot = targetSlots[vote.target];
                if (slot < 0)
                {
                    slot = static_cast<int>(sourceVotes.size());
                    sourceVotes.push_back(vote);
                }
                else
                {
                    sourceVotes[slot].score += vote.score;
                    if (vote.score > sourceVotes[slot].bestVoteScore)
                    {
                        sourceVotes[slot].bestVoteScore = vote.score;
                        sourceVotes[slot].homography = vote.homography;
                    }
                }
            }
        }

        for (const LineVote& vote : sourceVotes)
            targetSlots[vote.target] = -1;
        std::stable_sort(sourceVotes.begin(), sourceVotes.end(),
            [](const LineVote& a, const LineVote& b) { return a.score > b.score; });

        const std::size_t count = std::min(limit, sourceVotes.size());
        for (std::size_t rank = 0; rank < count; ++rank)
        {
            const LineVote& vote = sourceVotes[rank];
            l2 = lines2 + vote.target * 7;
            if (!tringulate3Dline(CN_ptr, l2, M1, C1, l1, pt3Ds.val, pt3Ds.val + 3))
                continue;

            match_cell[0] = i;
            match_cell[1] = mid1;
            match_cell[2] = vote.target;
            match_cell[3] = mid2;

            matchs_tempall.push_back(match_cell);
            match_plane_id.push_back(vote.homography);
            pt3Ds_tempall.push_back(pt3Ds);
            score_match.push_back(vote.score);

            // A source line can support a plane only once, even with several alternatives.
            if (lastPlaneVoter[vote.homography] != i)
            {
                lastPlaneVoter[vote.homography] = i;
                ++score_plane[vote.homography];
            }
        }
    }

    // eliminate contractory junc
    int *planes_line_i = planes_line_id;
    int *planes_line_j;
    bool is_best = true;

    for (int i = 0; i < hom_size; i++)
    {
        planes_line_i = planes_line_id + i * 4;

        if (score_plane[i] <= 0)
            continue;

        is_best = true;
        for (int j = i + 1; j < hom_size; j++)
        {
            planes_line_j = planes_line_id + j * 4;

            if (!((planes_line_i[0] == planes_line_j[0] && planes_line_i[1] != planes_line_j[1]) ||
                  (planes_line_i[0] == planes_line_j[2] && planes_line_i[1] != planes_line_j[3]) ||
                  (planes_line_i[2] == planes_line_j[0] && planes_line_i[3] != planes_line_j[1]) ||
                  (planes_line_i[2] == planes_line_j[2] && planes_line_i[3] != planes_line_j[3])))
                continue;
            /*
            printf("%d %d %d %d\n %d %d %d %d\n......\n",
                planes_line_i[0], planes_line_i[1], planes_line_i[2], planes_line_i[3],
                planes_line_j[0], planes_line_j[1], planes_line_j[2], planes_line_j[3]);
            getchar();
            */

            if (score_plane[i] >= score_plane[j])
            {
                score_plane[j] = 0;
            }
            else
            {
                score_plane[i] = 0;
                break;
            }
        }
    }

    std::vector<cv::Vec6f> acceptedPt3Ds;
    std::vector<cv::Vec4i> acceptedMatches;
    acceptedPt3Ds.reserve(match_plane_id.size());
    acceptedMatches.reserve(match_plane_id.size());

    for (int i = 0; i < match_plane_id.size(); i++)
    {
        if (score_plane[match_plane_id[i]] == 0)
            continue;

        if (score_match[i] == 0)
            continue;

        // Competing top-k hypotheses reach the multi-view track allocator.
        if (singleMatch)
        {
            is_best = true;

            for (int j = i + 1; j < match_plane_id.size(); j++)
            {
                if (matchs_tempall[i][2] != matchs_tempall[j][2])
                    continue;

                if (score_match[i] >= score_match[j])
                    score_match[j] = 0;
                else
                {
                    is_best = false;
                    break;
                }
            }

            if (is_best == false)
                continue;
        }

        acceptedPt3Ds.push_back(pt3Ds_tempall[i]);
        acceptedMatches.push_back(matchs_tempall[i]);
    }

    if (!acceptedMatches.empty())
    {
        match->addLine3D(cv::Mat(static_cast<int>(acceptedPt3Ds.size()), 6, CV_32FC1, acceptedPt3Ds.data()).clone(), task_id);
        match->pushMatch(cv::Mat(static_cast<int>(acceptedMatches.size()), 4, CV_32SC1, acceptedMatches.data()).clone(), task_id);
    }

}

void line2KDtree(cv::Mat lines_Mf, cv::Mat homo_Mf, cv::Mat *inter_knn_Mi, int support_H_num)
{
    // construct kdtree
    cv::flann::Index flannIndex(homo_Mf.colRange(0, 2), cv::flann::KDTreeIndexParams());

    // store amd query
    cv::Mat inter_2_pt3index_dist;

    flannIndex.knnSearch(lines_Mf.colRange(4, 6).clone(), *inter_knn_Mi, inter_2_pt3index_dist, support_H_num,
                         cv::flann::SearchParams());
}

void createMap(int imr, int imc, cv::Mat inter_lines_Mf, cv::Mat lines_Mf, cv::Mat &inter_map_)
{
    cv::Mat inter_Mat_ushort = cv::Mat::zeros(imr, imc, CV_32SC1);
    std::vector<int> xx, yy;
    int x1, y1, x2, y2;

    float *lines_p = (float *)lines_Mf.data;
    int *inter_Mat_p = (int *)inter_Mat_ushort.data;
    float *inter_lines_p = (float *)inter_lines_Mf.data;

    int ind = 0;

    for (int i = 0; i < lines_Mf.rows; i++)
    {
        ind = i * lines_Mf.cols;
        x1 = round(lines_p[ind]);
        y1 = round(lines_p[ind + 1]);
        x2 = round(lines_p[ind + 2]);
        y2 = round(lines_p[ind + 3]);

        Bresenham(x1, y1, x2, y2, xx, yy);

        for (int j = 0; j < xx.size(); j++)
        {
            if (xx.at(j) < 0 || yy.at(j) < 0 || xx.at(j) >= imc || yy.at(j) >= imr)
                continue;

            inter_Mat_p[yy.at(j) * inter_Mat_ushort.cols + xx.at(j)] = i + 1;

            // std::cout << sparse_inter_map.ref<short>(yy.at(j), xx.at(j)) << " " << inter_Mat_p[yy.at(j) *
            // inter_Mat_ushort.cols + xx.at(j)] << std::endl; std::getchar();
        }
    }

    int px, py;
    for (int i = 0; i < inter_lines_Mf.rows; i++)
    {
        ind = i * inter_lines_Mf.cols;

        px = inter_lines_p[ind + 2];
        py = inter_lines_p[ind + 3];

        if (px < 0 || py < 0 || px >= imc || py >= imr)
            continue;

        inter_Mat_p[py * inter_Mat_ushort.cols + px] = -i - 1;
    }

    inter_map_ = inter_Mat_ushort;
}

void createMap(int imr, int imc, cv::Mat lines_Mf, cv::Mat &inter_map_)
{
    cv::Mat inter_Mat_ushort = cv::Mat::zeros(imr, imc, CV_32SC1);
    std::vector<int> xx, yy;
    int x1, y1, x2, y2;

    float *lines_p = (float *)lines_Mf.data;
    int *inter_Mat_p = (int *)inter_Mat_ushort.data;

    int ind = 0;

    for (int i = 0; i < lines_Mf.rows; i++)
    {
        ind = i * lines_Mf.cols;

        x1 = round(lines_p[ind]);
        y1 = round(lines_p[ind + 1]);
        x2 = round(lines_p[ind + 2]);
        y2 = round(lines_p[ind + 3]);

        Bresenham(x1, y1, x2, y2, xx, yy);

        for (int j = 0; j < xx.size(); j++)
        {

            if (xx.at(j) < 0 || yy.at(j) < 0 || xx.at(j) >= imc || yy.at(j) >= imr)
                continue;

            inter_Mat_p[yy.at(j) * inter_Mat_ushort.cols + xx.at(j)] = i + 1;
        }
    }

    inter_map_ = inter_Mat_ushort;
}

void matchPair(SfMManager *sfm, MatchManager *match, int match_ind, float error_max, float ang_max, int topK)
{

    int mid1, mid2;
    match->iPairIndex(match_ind, mid1, mid2);

    if (sfm->iImageLineSize(mid1) == 0 || sfm->iImageLineSize(mid2) == 0)
    {
        return;
    }

    cv::Mat CM = sfm->iCameraMat(mid1);
    cv::Mat CN = sfm->iCameraMat(mid2);

    cv::Mat F, Ae;
    computeFAE(CM, CN, F, Ae);

    Ae = Ae.mul(-1);

    int rm2, cm2;
    sfm->iImSize(mid2, rm2, cm2);

    // load lines and intersections
    cv::Mat lines_range1, lines_range2, l2l_range1, l2l_range2;
    cv::Mat lines1_Mf, lines2_Mf, l2l_1_Mf, l2l_2_Mf;
    cv::Mat inter_range_i, line_range_i, line_range_2;

    lines_range1 = *(sfm->iImageLines(mid1));
    lines_range2 = *(sfm->iImageLines(mid2));
    if (lines_range1.cols < 11 || lines_range2.cols < 11)
        return;

    lines1_Mf = lines_range1.colRange(0, 7).clone();
    lines2_Mf = lines_range2.colRange(0, 7).clone();
    line_range_i = lines_range1.colRange(7, 11).clone();
    line_range_2 = lines_range2.colRange(7, 11).clone();

    l2l_range1 = *(sfm->iJunctionLines(mid1));
    l2l_range2 = *(sfm->iJunctionLines(mid2));

    l2l_1_Mf = l2l_range1.colRange(0, 8).clone();
    l2l_2_Mf = l2l_range2.colRange(0, 8).clone();
    inter_range_i = l2l_range1.colRange(8, 10).clone();

    cv::Mat l2l_Mf;

    createMap(rm2, cm2, l2l_2_Mf, lines2_Mf, l2l_Mf);

    float *M1 = sfm->iCamera33TransPtr(mid1);
    float *C1 = sfm->iCameraCenterPtr(mid1);
    cv::Mat homos_junc;
    cv::Mat planes_junc;
    cv::Mat planes_lineid_junc;

    if (sfm->iJunctionLines(mid1)->rows >= 1 && sfm->iJunctionLines(mid2)->rows >= 1)
        findHomography((float *)inter_range_i.data, (float *)l2l_1_Mf.data, l2l_1_Mf.rows, (float *)l2l_2_Mf.data,
                       l2l_2_Mf.rows, (int *)l2l_Mf.data, (float *)lines1_Mf.data, (float *)lines2_Mf.data, CM, CN, Ae,
                       F, M1, C1, rm2, cm2, homos_junc, planes_junc, planes_lineid_junc, error_max, ang_max, match_ind,
                       (const float *)line_range_i.data, (const float *)line_range_2.data);

    cv::Mat parral_map;
    cv::Mat homos_parra;
    cv::Mat planes_parra;
    cv::Mat planes_lineid_parra;

    cv::Mat parra_Lines1 = *sfm->iParraLines(mid1);
    cv::Mat parra_Lines2 = *sfm->iParraLines(mid2);

    if (parra_Lines1.rows >= 1 && parra_Lines2.rows >= 1)
    {
        createMap(rm2, cm2, parra_Lines2.colRange(2, parra_Lines2.cols).clone(), parral_map);
        findPLHomography(parra_Lines1, parra_Lines2, (int *)parral_map.data, (float *)lines1_Mf.data,
                         (float *)lines2_Mf.data, line_range_i, CM, CN, Ae, F, M1, C1, rm2, cm2, homos_parra,
                         planes_parra, planes_lineid_parra, error_max, ang_max, match_ind,
                         (const float *)line_range_2.data);
    }

    cv::Mat homos;
    cv::Mat planes;
    cv::Mat planes_lineid;

    int supportnum = SUPPORT_HOMO_NUM;

    if (homos_parra.rows + homos_junc.rows <= 0)
    {
        return;
    }
    else if (homos_parra.rows == 0)
    {
        homos = homos_junc;
        planes = planes_junc;
        planes_lineid = planes_lineid_junc;
    }
    else if (homos_junc.rows == 0)
    {
        homos = homos_parra;
        planes = planes_parra;
        planes_lineid = planes_lineid_parra;
    }
    else
    {

        cv::vconcat(homos_junc, homos_parra, homos);
        cv::vconcat(planes_junc, planes_parra, planes);
        cv::vconcat(planes_lineid_junc, planes_lineid_parra, planes_lineid);
    }

    supportnum = std::min(supportnum, homos.rows);

    cv::Mat line_knn_Mi;

    if (homos.rows <= supportnum + 10)
    {
        // create adjacent matrix
        line_knn_Mi = cv::Mat::zeros(lines1_Mf.rows, supportnum, CV_32SC1);

        for (int i = 0; i < lines1_Mf.rows; i++)
            for (int j = 0; j < supportnum; j++)
                line_knn_Mi.at<int>(i, j) = j;
    }
    else
        line2KDtree(lines1_Mf, homos, &line_knn_Mi, supportnum);

    cv::Mat pt3Ds, matches_r2l;
    // printf("match in %d %d %d in\n", homos.rows, lines1_Mf.rows, match_ind);

    // match for single lines
    float dist = error_max;

    float *M2 = sfm->iCamera33TransPtr(mid2);
    float *C2 = sfm->iCameraCenterPtr(mid2);

    guidedMatching(match, mid1, mid2, match_ind, (float *)lines1_Mf.data, (float *)line_range_i.data,
                   (int *)line_knn_Mi.data, (float *)lines2_Mf.data, l2l_Mf, lines1_Mf.rows, lines2_Mf.rows,
                   (float *)homos.data, (float *)planes.data, (int *)planes_lineid.data, homos.rows, CM, CN, F, M1,
                   C1, M2, C2, line_knn_Mi.cols, dist, rm2, cm2, topK, (const float *)line_range_2.data);

    std::cout << "matched out " << match_ind << '\n';
}
